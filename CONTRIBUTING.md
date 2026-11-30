# Contributing to PitWall AI

Thanks for helping. Bug reports, ideas and pull requests are all welcome.

## Reporting a bug or asking for a feature

[Open an issue](https://github.com/ariel54467/F1-Machine-Learning/issues/new/choose) and pick a form.
For the live engineer, the most useful things to include are:

- the game (F1 23, 24 or 25), and whether you play on PC or a console
- your telemetry settings (UDP format, send rate, port)
- what the engineer said or did, and what you expected
- whether the AI engineer was on (the Live page says which engineer is answering)

A recording of the race helps a lot. Every live session is saved in its own folder in `backend/data/game/` (named by date, time and track); zip that folder and attach it if you can.
It holds only the game's telemetry, but in online races that includes the other players' names.

## Setting up

Follow [Running it locally](README.md#running-it-locally). On Windows, `dev.ps1` sets everything up and starts both servers.
No game? `python -m scripts.fake_game --speed 8` (in `backend/`) sends a made-up race to the Live page.

You don't need an Anthropic API key to work on PitWall AI: without one, the basic engineer answers, and the tests use a fake Claude client.

## Before you open a pull request

Run what CI runs:

```bash
cd backend && python -m pytest -q      # backend tests: synthetic data, no network, no API key
cd frontend && npm run build           # typecheck + production build
```

- Keep each pull request to one change, and say what it changes and how you checked it.
- Add or update a test when you change behaviour in the backend.
- For a change to a page, a screenshot before and after helps the review.
- Don't commit API keys, `.env` files, recordings (`backend/data/`) or build output (`frontend/dist/`).

## Where things are

The [project structure](README.md#project-structure) in the README lists every module. The live engineer is in `backend/app/live/` (talking to it: `talk.py`) and `frontend/src/pages/Live.tsx`.
