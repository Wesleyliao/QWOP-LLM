"""Browser-side QWOP adapter (design section 3).

Reuses the QWOP-RL game assets and JS hooks. Unlike the old gym environment,
nothing here sleeps per action: set_action() returns immediately and the harness
owns the clock. Key events are sent only when the desired key state changes.

Keys and frame captures go through Chrome DevTools Protocol via Selenium
(Input.dispatchKeyEvent / Page.captureScreenshot): they reach the page document
regardless of OS window focus or accessibility permissions, and stay far inside
the 100 ms tick budget (measured ~10 ms per tick against a visible window).
"""

from __future__ import annotations

import base64
import functools
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from selenium import webdriver
from selenium.common.exceptions import WebDriverException
from selenium.webdriver.chrome.options import Options

from .config import ACTION_KEYS, GAME_KEYS, Config
from .state_features import build_state_features, finite_float

# DOM keyCode values for keys the game binds: q/w/o/p gameplay, r + space for
# reset (matching the QWOP-RL environment's reset gesture).
_KEY_CODES: dict[str, int] = {"q": 81, "w": 87, "o": 79, "p": 80, "r": 82, " ": 32}

_CANVAS_RECT_JS = (
    "const c=document.querySelector('canvas');"
    "if (!c) throw new Error('game canvas not found');"
    "const r=c.getBoundingClientRect();"
    "return {x: r.x, y: r.y, width: r.width, height: r.height};"
)


@dataclass(frozen=True)
class Frame:
    frame_id: int
    png: bytes
    captured_at: float  # time.monotonic()


@dataclass(frozen=True)
class GameState:
    score: float
    score_time: float
    torso_x: float
    torso_y: float
    done: bool
    timed_out: bool
    # Flat, numeric controller inputs.  This trailing default keeps the
    # original six-argument constructor backwards compatible.
    features: Mapping[str, float] = field(
        default_factory=dict, compare=False, hash=False
    )


@dataclass(frozen=True)
class BrowserObservation:
    """One atomic browser read, including the source values behind features.

    Normal controllers should consume :attr:`state`.  Demonstration recorders
    retain the raw mappings so a legacy observation contract can be rebuilt
    exactly without issuing a second, temporally different browser read.
    """

    state: GameState
    raw_game_state: Mapping[str, object] = field(compare=False, hash=False)
    raw_body_state: Mapping[str, object] = field(compare=False, hash=False)


class _GameServer:
    """Serves the bundled game/ directory on localhost for Chrome."""

    def __init__(self, game_dir: Path, port: int):
        class _QuietHandler(SimpleHTTPRequestHandler):
            def log_message(self, *args) -> None:  # keep run output readable
                pass

        self._server = ThreadingHTTPServer(
            ("127.0.0.1", port),
            functools.partial(_QuietHandler, directory=str(game_dir)),
        )
        self._server.daemon_threads = True
        self._thread = threading.Thread(
            target=self._server.serve_forever, name="qwop-game-server", daemon=True
        )
        self._thread.start()

    @property
    def port(self) -> int:
        return int(self._server.server_address[1])

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


class QWOPEnvironment:
    def __init__(self, config: Config, game_dir: Path | None = None):
        self.config = config
        repo_root = Path(__file__).resolve().parents[2]
        self._game_dir = game_dir or repo_root / "game"
        self._server = _GameServer(self._game_dir, config.game_port)
        self._driver = self._make_driver()
        self._pressed: set[str] = set()
        self._canvas_rect: dict | None = None
        self._next_frame_id = 0
        self._previous_features: dict[str, float] | None = None
        self._previous_score_time: float | None = None
        self._driver.get(f"http://127.0.0.1:{self._server.port}/Athletics.html")
        self._wait_for_game_ready()
        self._ensure_running()

    # -- lifecycle -----------------------------------------------------------

    @property
    def browser_provenance(self) -> dict[str, str | None]:
        """Stable browser/driver identity for execution-cohort comparisons."""

        capabilities = self._driver.capabilities or {}
        chrome = capabilities.get("chrome")
        chrome = chrome if isinstance(chrome, Mapping) else {}
        driver_version = chrome.get("chromedriverVersion")
        if isinstance(driver_version, str):
            driver_version = driver_version.split(" ", 1)[0]
        return {
            "browser_name": capabilities.get("browserName"),
            "browser_version": capabilities.get("browserVersion"),
            "driver_version": driver_version,
            "platform_name": capabilities.get("platformName"),
        }

    def _make_driver(self) -> webdriver.Chrome:
        opts = Options()
        if self.config.headless:
            # Experimental: headless Chrome's frame scheduling makes the game
            # engine's fixed-timestep loop burst and stall against wall time;
            # visible windows track real time accurately.
            opts.add_argument("--headless=new")
        opts.add_argument("--window-size=1280,800")
        opts.add_argument("--mute-audio")
        opts.add_argument("--disable-infobars")
        opts.add_argument("--autoplay-policy=no-user-gesture-required")
        # Keep simulation timing steady when the window loses focus or is
        # covered by other applications during long runs.
        opts.add_argument("--disable-background-timer-throttling")
        opts.add_argument("--disable-backgrounding-occluded-windows")
        opts.add_argument("--disable-renderer-backgrounding")
        if self.config.chrome_binary:
            opts.binary_location = self.config.chrome_binary
        return webdriver.Chrome(options=opts)

    def _wait_for_game_ready(self, timeout_s: float = 30.0) -> None:
        """Wait until the game bundle has evaluated and exposed its state hooks.

        Parcel loading is asynchronous; a fixed sleep races against it on a
        cold cache or busy machine.
        """
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                if self._driver.execute_script(
                    "return typeof globalgamestate !== 'undefined'"
                    " && typeof globalbodystate !== 'undefined';"
                ):
                    return
            except WebDriverException:
                pass  # page still navigating
            time.sleep(0.2)
        raise RuntimeError("QWOP game did not expose its state hooks in time")
    # -- game start ----------------------------------------------------------
    #
    # The engine freezes physics until its first real mousedown sets
    # firstClick (the "click to begin" intro), and scoreTime is wall-clock
    # based, so a fresh-looking score says nothing about whether the
    # simulation is actually running. We dismiss the intro with CDP mouse
    # events at the canvas center, then verify behaviorally: pulsing a key
    # must move a joint.

    _BODY_SNAPSHOT_JS = (
        "const b=globalbodystate;"
        "const p=(part)=>{const s=b[part]||{};return [s.position_x, s.position_y];};"
        "return [...p('torso'), ...p('rightThigh'), ...p('leftThigh'),"
        " ...p('rightCalf'), ...p('leftCalf')];"
    )

    def _dispatch_canvas_click(self) -> None:
        """Synthesize a full mouse press+release on the canvas via CDP."""
        rect = self._canvas_rect or self._load_canvas_rect()
        x = rect["x"] + rect["width"] / 2.0
        y = rect["y"] + rect["height"] / 2.0
        for event_type in ("mousePressed", "mouseReleased"):
            self._driver.execute_cdp_cmd(
                "Input.dispatchMouseEvent",
                {
                    "type": event_type,
                    "x": x,
                    "y": y,
                    "button": "left",
                    "clickCount": 1,
                },
            )

    def _body_snapshot(self) -> list[float]:
        """Joint positions; parts can be unpopulated right after load, so
        None entries are dropped and callers treat short snapshots as
        not-ready rather than as evidence the engine is frozen."""
        values = self._driver.execute_script(self._BODY_SNAPSHOT_JS) or []
        return [float(v) for v in values if isinstance(v, (int, float))]

    def _engine_running(self) -> bool:
        """True when a key pulse provably moves the ragdoll."""
        try:
            before = self._body_snapshot()
            if len(before) < 4:
                return False  # world not spawned yet
            self._send_key("q", True)
            time.sleep(0.25)
            after = self._body_snapshot()
            return len(after) >= 4 and before != after
        except WebDriverException:
            return False
        finally:
            try:
                self._send_key("q", False)
            except Exception:
                pass

    def _engine_running_passive(self) -> bool:
        """True when the ragdoll micro-moves without any input.

        Non-invasive, so it is safe to run right before an episode: the
        key-pulse probe kicks the runner and can decide the whole episode.
        """
        try:
            before = self._body_snapshot()
            if len(before) < 4:
                return False
            time.sleep(0.4)
            after = self._body_snapshot()
            return len(after) >= 4 and before != after
        except WebDriverException:
            return False

    def _ensure_running(self, timeout_s: float = 15.0) -> None:
        """Verify the simulation steps; dismiss the intro overlay if not."""
        if self._engine_running_passive():
            return
        deadline = time.monotonic() + timeout_s
        while True:
            # Click first: the canvas click dismisses overlays without
            # perturbing a settled runner, while the key-pulse probe kicks it.
            self._dispatch_canvas_click()
            time.sleep(0.4)
            if self._engine_running_passive():
                return
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    "QWOP engine never started (intro overlay not dismissed)"
                )
            if self._engine_running():
                return

    def close(self) -> None:
        for closer in (self.release_all_keys, self._quit_driver, self._server.close):
            try:
                closer()
            except Exception:
                pass

    def _quit_driver(self) -> None:
        self._driver.quit()

    def __enter__(self) -> "QWOPEnvironment":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    # -- keyboard ------------------------------------------------------------

    def _send_key(self, key: str, down: bool) -> None:
        code = _KEY_CODES[key]
        self._driver.execute_cdp_cmd(
            "Input.dispatchKeyEvent",
            {
                "type": "keyDown" if down else "keyUp",
                "windowsVirtualKeyCode": code,
                "nativeVirtualKeyCode": code,
                "code": "Space" if key == " " else f"Key{key.upper()}",
                "key": key,
            },
        )

    # -- actions -------------------------------------------------------------

    def set_action(self, action_index: int) -> frozenset[str]:
        """Press/release keys so the held set matches the action. Never sleeps."""
        desired = set(ACTION_KEYS[action_index]) & GAME_KEYS
        for char in sorted(desired - self._pressed):
            self._send_key(char, True)
            self._pressed.add(char)
        for char in sorted(self._pressed - desired):
            self._send_key(char, False)
            self._pressed.discard(char)
        return frozenset(self._pressed)

    def release_all_keys(self) -> None:
        for char in list(self._pressed):
            try:
                self._send_key(char, False)
            except Exception:
                pass
        self._pressed.clear()

    # -- observation ---------------------------------------------------------

    def capture_frame(self) -> Frame:
        """Grab the game canvas via a clipped compositor screenshot."""
        clip = dict(self._canvas_rect or self._load_canvas_rect(), scale=1)
        try:
            data = self._driver.execute_cdp_cmd(
                "Page.captureScreenshot", {"format": "png", "clip": clip}
            )["data"]
        except (WebDriverException, KeyError):
            # Canvas moved/re-created (e.g. after a resize); refresh once.
            self._canvas_rect = None
            clip = dict(self._load_canvas_rect(), scale=1)
            data = self._driver.execute_cdp_cmd(
                "Page.captureScreenshot", {"format": "png", "clip": clip}
            )["data"]
        self._next_frame_id += 1
        return Frame(self._next_frame_id, base64.b64decode(data), time.monotonic())

    def _load_canvas_rect(self) -> dict:
        self._canvas_rect = self._driver.execute_script(_CANVAS_RECT_JS)
        return self._canvas_rect

    def read_observation(self) -> BrowserObservation:
        """Read scalar, feature, and raw browser state in one JS round trip."""

        raw_game_state, raw_body_state = self._driver.execute_script(
            "return [globalgamestate, globalbodystate];"
        )
        game_state = raw_game_state if isinstance(raw_game_state, Mapping) else {}
        body_state = raw_body_state if isinstance(raw_body_state, Mapping) else {}
        torso = body_state.get("torso", {}) or {}
        torso = torso if isinstance(torso, Mapping) else {}
        score_time = finite_float(game_state.get("scoreTime"))
        continuing_episode = (
            self._previous_score_time is not None
            and score_time >= self._previous_score_time
        )
        dt_s = (
            score_time - self._previous_score_time
            if continuing_episode and score_time > self._previous_score_time
            else None
        )
        features = build_state_features(
            body_state,
            previous_features=self._previous_features if continuing_episode else None,
            dt_s=dt_s,
        )
        self._previous_features = features
        self._previous_score_time = score_time
        timed_out = score_time >= self.config.max_episode_secs
        done = bool(game_state.get("gameEnded")) or bool(game_state.get("gameOver")) or timed_out
        state = GameState(
            score=finite_float(game_state.get("score")),
            score_time=score_time,
            torso_x=features["torso.x"],
            torso_y=features["torso.y"],
            done=done,
            timed_out=timed_out,
            features=features,
        )
        return BrowserObservation(
            state=state,
            raw_game_state=game_state,
            raw_body_state=body_state,
        )

    def read_state(self) -> GameState:
        """Read the normalized controller state.

        This compatibility wrapper intentionally delegates to the atomic raw
        observation path so all readers share identical history semantics.
        """

        return self.read_observation().state

    # -- reset ---------------------------------------------------------------

    def reset(self) -> None:
        """Restart the run with an R + space tap, then wait for a fresh state."""
        self.release_all_keys()
        self._clear_state_history()
        for key in ("r", " "):
            self._send_key(key, True)
        time.sleep(0.05)
        for key in (" ", "r"):
            self._send_key(key, False)

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            state = self.read_state()
            if not state.done and state.score_time < 0.5:
                # A fresh scoreTime is wall-clock based and proves nothing
                # about the simulation; verify the engine actually steps.
                self._ensure_running()
                # The readiness read above must not become the previous sample
                # for the episode's first actual control observation.
                self._clear_state_history()
                return
            time.sleep(0.1)
        raise RuntimeError("QWOP did not reset within 5s")

    def reset_legacy_policy(self) -> None:
        """Reproduce QWOP-RL's policy reset without a 400 ms pose probe.

        The legacy Gym environment held R+space for one 100 ms action interval
        and returned its initial observation immediately afterward.  Calling
        :meth:`reset` would add the FSM harness's passive engine-motion probe,
        moving a feedback policy roughly four training ticks away from its
        reset-state distribution.  Construction has already verified that the
        engine runs, so the expert recorder can safely use this narrower path.
        """

        self.release_all_keys()
        self._clear_state_history()
        for key in ("r", " "):
            self._send_key(key, True)
        time.sleep(0.1)
        for key in (" ", "r"):
            self._send_key(key, False)

        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            state = self.read_state()
            if not state.done and state.score_time < 0.5:
                self._clear_state_history()
                return
            time.sleep(0.01)
        raise RuntimeError("QWOP did not enter a fresh legacy-policy episode")

    def _clear_state_history(self) -> None:
        self._previous_features = None
        self._previous_score_time = None
