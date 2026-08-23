# QWOP LLM Harness — MVP Design

## 1. Motivation

The goal is to see whether a general multimodal model can learn to play QWOP through experience without fine-tuning.

The main challenge is speed. QWOP needs actions every ~100 ms, while a hosted vision model may take several hundred milliseconds to answer. The game cannot pause while the model thinks.

The harness solves this by having the model plan a short sequence of future actions. The game executes those actions on a fixed clock while the next model request runs in the background.

After each episode, a learner reviews what happened and rewrites a small strategy note for the next episode. Model weights never change; improvement comes from the saved strategy and episode history.

The MVP should answer one practical question:

> Can we build a complete loop that observes QWOP, asks a vision model for future actions, executes them in real time, records the result, and carries a learned strategy into the next episode?

This document is a blueprint for building that loop. Careful comparisons and research experiments can come after it works reliably.

---

## 2. MVP Scope

The MVP includes:

- The local QWOP game from [QWOP-RL](https://github.com/Wesleyliao/QWOP-RL)
- A 100 ms action clock
- Three recent game frames per model request
- A fast multimodal actor that returns a short action sequence
- A future-action queue so inference never pauses the game
- Episode recording and basic metrics
- An after-episode learner that updates a small policy file
- A command that runs multiple episodes end to end

It does not include fine-tuning, mid-episode learning, parallel actor requests, retrieval systems, simulator branching, formal experiment suites, or a polished UI.

---

## 3. Existing QWOP-RL Work

Reuse the game and environment knowledge from the existing repository instead of rebuilding QWOP.

Relevant pieces:

- [`game/`](https://github.com/Wesleyliao/QWOP-RL/tree/main/game) contains the local browser version of QWOP.
- [`host_game.py`](https://github.com/Wesleyliao/QWOP-RL/blob/main/host_game.py) serves the game locally.
- [`game/env.py`](https://github.com/Wesleyliao/QWOP-RL/blob/main/game/env.py) opens Chrome, sends keys, reads game state, and defines the action space.
- [`game/QWOP2.min.js`](https://github.com/Wesleyliao/QWOP-RL/blob/main/game/QWOP2.min.js) exposes `globalgamestate` and `globalbodystate` for Python to read.

The historical action set is:

```text
0  qw       6  w
1  qo       7  op
2  qp       8  o
3  q        9  p
4  wo      10  noop
5  wp
```

The old environment holds each action for 100 ms, which is a good starting control rate.

### What to reuse

- The browser game and assets
- The 11-action mapping
- The JavaScript game and body-state hooks
- Reset and terminal-state behavior
- Score and body-position access

### What to replace

The old `step()` method presses keys, sleeps for 100 ms, and then reads state. That makes model inference and game timing difficult to separate.

The new adapter should split those responsibilities:

```text
set_action(action)   # returns immediately
capture_frame()
read_state()
reset()
```

The harness—not the environment’s `step()` method—owns the 100 ms clock.

For the MVP, continue using Chrome, Selenium, and keyboard events. Only send key-up or key-down events when the desired key state changes. This avoids releasing and repressing the same keys every tick.

Use privileged body state only for recording distance, detecting falls, and selecting useful episode windows. The actor receives screenshots, not body coordinates.

---

## 4. End-to-End Architecture

```text
                     ┌──────────────────────┐
                     │ after-episode learner│
                     │ updates POLICY.md    │
                     └──────────┬───────────┘
                                │
                                ▼
┌─────────┐   frames      ┌──────────────┐
│  QWOP   │ ────────────► │ vision actor │
│ browser │               │ future plan  │
└────┬────┘               └──────┬───────┘
     │                           │
     │ state                     │ action sequence
     ▼                           ▼
┌──────────┐              ┌──────────────┐
│ recorder │              │ action queue │
└──────────┘              └──────┬───────┘
                                 │ one action / 100 ms
                                 └──────────────► QWOP
```

There are two loops:

1. **Game loop:** executes one queued action every 100 ms and records the resulting frame and state.
2. **Learning loop:** runs after an episode, reviews selected evidence, and updates the strategy for the next episode.

The model never blocks the game loop.

---

## 5. Acting Ahead of Latency

### 5.1 Basic approach

The actor does not answer “what should I press right now?” Its answer will arrive too late.

Instead, each request says:

```text
Here are the latest frames.
Here are the actions that will run while you are thinking.
Return the next 10 actions, starting 500 ms from now.
Each action lasts 100 ms.
```

Initial timing values:

```text
CONTROL_MS = 100
PLAN_EVERY_MS = 300
PLAN_DELAY_MS = 500
PLAN_STEPS = 10
FRAME_OFFSETS_MS = [-200, -100, 0]
```

These are starting values, not permanent choices. Measure real actor latency and increase `PLAN_DELAY_MS` if too many answers arrive late.

### 5.2 Action queue

When sending a request:

1. Record the current control slot.
2. Choose a target slot `PLAN_DELAY_MS` in the future.
3. Include every already-scheduled action before that target in the prompt.
4. Ask for exactly `PLAN_STEPS` labels.

When the response arrives:

- Install it only if its target slot is still in the future.
- Reject it if the episode has ended or reset.
- Reject it if the output is malformed.
- Otherwise replace the uncommitted queue beginning at its target slot.

Only one actor request is in flight in the MVP. This keeps plan ordering simple.

### 5.3 Running out of planned actions

Pre-fill the initial queue with `noop`.

If a request fails or arrives late:

1. Continue the remaining previous plan.
2. If the plan is exhausted, repeat its last action for at most three ticks.
3. Then use `noop` until a valid plan arrives.

Log whenever fallback behavior is used.

---

## 6. Actor Input and Output

### 6.1 Visual input

Keep the latest few frames in an in-memory ring buffer. Build one composite image with three panes:

```text
200 ms ago | 100 ms ago | now
```

Each pane should show:

- The complete runner
- Feet and ground contact
- Enough space around the runner to see leaning and motion
- No browser chrome

Capture the game canvas or game element directly if possible. Start with a modest fixed resolution and increase it only if the model cannot read the pose.

### 6.2 Actor prompt

```text
You control the runner in QWOP.
Travel as far right as possible without falling.

Actions:
A=qw B=qo C=qp D=q E=wo F=wp
G=w H=op I=o J=p K=none

CURRENT STRATEGY:
<contents of POLICY.md>

RECENT EXECUTED ACTIONS:
<last 500 ms>

ACTIONS THAT WILL EXECUTE BEFORE YOUR PLAN STARTS:
<scheduled actions>

The image contains three game states from oldest to newest.
Return exactly <PLAN_STEPS> action letters for consecutive 100 ms slots.
```

Use provider-supported structured output if available:

```json
{"actions":["C","C","E","E","E","C","C","E","E","E"]}
```

The actor should not return an explanation. Save the full raw response for debugging.

`ActorClient.plan()` should be async. Its input contains the episode and target slots, composite image, recent and scheduled actions, and policy text. Its result contains the action labels, timing, episode ID, target slot, request ID, and raw response.

---

## 7. Episode Recording

Store each run under:

```text
runs/<run_id>/
  config.json
  POLICY.md
  episodes/
    0001/
      summary.json
      events.jsonl
      actor_requests.jsonl
      frames/
      learner_input.json
      learner_output.json
```

At every tick, record the slot and time, action and pressed keys, score and torso position, terminal state, frame ID, source request, and fallback status.

At episode end, record duration, score, maximum and net distance, terminal reason, request/error/fallback counts, and policy version.

Use JSONL for event streams so an interrupted run still leaves readable data.

---

## 8. After-Episode Learning

The learner runs once after each episode. It receives:

- The current `POLICY.md`
- Episode summary
- Complete action sequence
- A short best-progress window
- The final second before the fall
- The previous best episode summary

Use body-state distance only to select the windows and calculate metrics. The learner should inspect the screenshots and actions when explaining behavior.

Learner prompt:

```text
You are improving a short strategy for a vision model playing QWOP.

Review the current policy and the supplied episode evidence.
Identify what appeared to help, what likely caused the fall, and one change
to try next episode. Actions can have delayed effects.

Rewrite the policy in at most 400 words. Keep useful existing information
unless this episode provides evidence against it. Do not include analysis or
episode-specific narration in the final policy.
```

Write the learner’s complete response to the episode folder. Validate the final policy length, then atomically replace `POLICY.md` before the next reset.

Start with a small neutral policy:

```text
Observe pose, motion, balance, and which foot is supporting the runner.
Use the recent frames and scheduled actions to plan ahead.
Prefer controlled forward progress over large movements that cause a fall.
```

Do not seed it with a known QWOP gait. The learner should discover useful action patterns from its episodes.

---

## 9. Proposed Code Layout

```text
qwop-llm/
  game/                         # copied or referenced QWOP-RL game assets
  src/qwop_llm/
    config.py                   # timings, models, paths
    environment.py              # browser, keys, frame, state, reset
    scheduler.py                # 100 ms clock and future action queue
    observation.py              # frame ring and actor input
    actor.py                    # multimodal API client
    recorder.py                 # JSONL events and episode files
    learner.py                  # after-episode policy update
    runner.py                   # coordinates full run
  prompts/
    actor.txt
    learner.txt
  tests/
    test_scheduler.py
    test_actor_parsing.py
    test_episode_reset.py
  main.py
```

Main command:

```bash
python main.py run --episodes 10
```

Initial options should cover actor model, learner model, episode count, headless mode, frame saving, policy path, and learning on/off.

---

## 10. Runtime Flow

```python
initialize config, environment, actor, learner, and recorder

for episode_number in range(num_episodes):
    environment.reset()
    scheduler.reset_with_noop_plan()
    recorder.start_episode()

    while not environment.done:
        # Runs every 100 ms.
        action = scheduler.action_for_current_slot()
        environment.set_action(action)

        frame = environment.capture_frame()
        state = environment.read_state()
        recorder.record_tick(action, frame, state)
        observation_buffer.add(frame, action, state)

        if scheduler.actor_request_due() and not actor_request_in_flight:
            launch actor.plan(...) as a background task

        if actor response is ready:
            validate and install its future action plan

        wait until the next 100 ms deadline

    environment.release_all_keys()
    summary = recorder.finish_episode()

    evidence = recorder.build_learner_evidence(summary)
    new_policy = await learner.update_policy(evidence)
    validate and save new_policy

environment.close()
```

The real implementation should use a monotonic clock and calculate each deadline from the episode start. Do not repeatedly sleep for 100 ms, because small errors would accumulate across the episode.

---

## 11. Build Order

### Step 1 — Port the environment

- Run the local QWOP game in a current browser.
- Reset it and read `globalgamestate` / `globalbodystate`.
- Capture the game image.
- Apply every action without a blocking sleep.

Done when a simple script can execute a hard-coded action sequence and record frames and distance.

### Step 2 — Build the action clock and queue

- Execute actions every 100 ms.
- Add future plans by target slot.
- Add late-response rejection and fallback behavior.
- Test it using a fake actor with random delays.

Done when game timing continues correctly while the fake actor is slow or fails.

### Step 3 — Connect the vision actor

- Build the three-frame composite.
- Send the actor prompt.
- Parse exactly 10 actions.
- Install valid plans into the queue.
- Record request latency and raw responses.

Done when the model controls one complete episode without blocking the game.

### Step 4 — Add episode recording

- Write tick events, requests, frames, and summary metrics.
- Confirm a failed run can still be inspected.

Done when an episode can be understood from its saved folder.

### Step 5 — Add the learner

- Select the best-progress and final-fall windows.
- Ask the learner to rewrite `POLICY.md`.
- Use the new policy in the following episode.

Done when one command runs several episodes and produces a versioned strategy trail.

---

## 12. MVP Definition of Done

The MVP is complete when:

1. `python main.py run --episodes 10` starts the game and finishes ten episodes without manual input.
2. The game continues at a fixed 100 ms action rate while model requests run.
3. Every executed action can be traced to an actor plan or documented fallback.
4. Late, invalid, and post-reset responses are safely ignored.
5. Each episode contains frames, actions, timing, metrics, and model requests.
6. `POLICY.md` is updated after each episode and used by the next one.
7. The saved output is sufficient to replay the action timeline and debug failures.

Performance does not need to be good yet. The first milestone is a reliable end-to-end learning loop. Once that exists, the next work is straightforward: tune timing and image inputs, compare learning on versus off, and determine whether the policy improves across episodes.
