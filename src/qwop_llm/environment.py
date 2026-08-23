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
from dataclasses import dataclass
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from selenium import webdriver
from selenium.common.exceptions import WebDriverException
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By

from .config import ACTION_KEYS, GAME_KEYS, Config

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
        self._driver.get(f"http://127.0.0.1:{self._server.port}/Athletics.html")
        self._wait_for_game_ready()
        self._click_to_focus()

    # -- lifecycle -----------------------------------------------------------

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

    def _click_to_focus(self) -> None:
        try:
            self._driver.find_element(By.XPATH, "//body").click()
        except WebDriverException:
            pass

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

    def read_state(self) -> GameState:
        game_state, body_state = self._driver.execute_script(
            "return [globalgamestate, globalbodystate];"
        )
        torso = body_state.get("torso", {}) or {}
        score_time = float(game_state.get("scoreTime") or 0)
        timed_out = score_time >= self.config.max_episode_secs
        done = bool(game_state.get("gameEnded")) or bool(game_state.get("gameOver")) or timed_out
        return GameState(
            score=float(game_state.get("score") or 0),
            score_time=score_time,
            torso_x=float(torso.get("position_x") or 0),
            torso_y=float(torso.get("position_y") or 0),
            done=done,
            timed_out=timed_out,
        )

    # -- reset ---------------------------------------------------------------

    def reset(self) -> None:
        """Restart the run with an R + space tap, then wait for a fresh state."""
        self.release_all_keys()
        for key in ("r", " "):
            self._send_key(key, True)
        time.sleep(0.05)
        for key in (" ", "r"):
            self._send_key(key, False)

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            state = self.read_state()
            if not state.done and state.score_time < 0.5:
                return
            time.sleep(0.1)
        raise RuntimeError("QWOP did not reset within 5s")
