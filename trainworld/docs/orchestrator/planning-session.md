# A planning session she talks to

A design that needs a lot of talking with Anita gets its own session: one topic, one conversation, a checked plan at the
end. Her 12-23, after the first one (T-6730, trips abroad): "i think this planning agent thing went quite nice. so i guess
lets make this a pattern that we can do in the future."

## When
- She asks for one, or a design needs more than a few answers from her and is crowding out an orchestrator's other work:
  then offer it, and start it on her yes.
- A plan with one or two open questions doesn't need it: a planner subagent and a question in the For you block will do.

## Starting it
1. The orchestrator that owns the topic starts it (demand and world data: world data; the rest: the main one).
2. `start_session`: `initiation` "user_asked", `context` "fresh", `use_worktree` false, title "<Topic> planning (T-x)".
   It is a session, not a subagent, so that she can talk to it.
3. Model: Fable, the exception she made to "no Fable" for this kind of session. `start_session` doesn't apply a model
   that costs more than yours: set it with `set_session_model`, and if a turn already began on another model, stop it and
   send the first message again.
4. File the task first if there is none, and link the session in your message to her and in your handoff.

## The brief
- **Role:** it owns the design and the plan until it is ready to build. It builds nothing.
- **Read first:** CLAUDE.md, the task's notes and earlier plans, the docs for that part of the game.
- **What is decided,** in her words with dates, apart from what is only a leaning. **What is open**, in the order to take it.
- **First thing to show her:** one table or picture that gives her something to react to.
- **How to talk with her:** explain from the basics with one worked example. Answer the question she asked. Define a term
  once and keep to it. Every number in a table can be compared with the others, and every number in the text is in the
  table. Say what is a guess. A leaning isn't a decision, and nothing is decided while she is still working it out. Read
  the record of her calls before asking her anything.
- **Limits:** it reads anything, runs scripts in its own scratch folder, uses the web, starts helpers and runs the plan
  check. It edits and commits only its own `notes/T-x*.md`, by explicit path, and never pushes. Heavy runs, code, data,
  TASKS.md and the handoffs stay with the orchestrators.
- **Done when** she has agreed the design, the plan has passed its check (`plan-check.md`), and it is split into landings
  with an owner, an order and builder minutes.

## While it runs
- She talks to it directly. **Don't relay its reports to her** (her 12-23: "u dont have to relay stuff from trips abroad
  session, i message them directly"). Pass on to it anything she says about the topic elsewhere.
- It keeps a table of her calls, with her words, at the top of `notes/T-x.md`, and its state in `notes/T-x-state.md`, so
  another session can pick it up.
- Don't edit its notes or do its work beside it.

## Handing over
It messages the orchestrator that started it: where the plan, the check and her calls are, the landings with owners, order
and minutes, what must be looked up before building, the acks due to her, and when she looks. The orchestrator agrees the order with
the other one, files the first landing, and writes the rest in its handoff. The session stays open for her questions
until the last landing is in.
