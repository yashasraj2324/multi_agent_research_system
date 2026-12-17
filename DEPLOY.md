# Deploying the live demo

```
Browser ──> Next.js on Vercel ──> demo_api (FastAPI) on a Hugging Face Space ──> Azure OpenAI + Tavily
            per-visitor quota        shared secret, daily cap,                    (keys live only here)
            (signed cookie)          one run at a time
```

Two repos:

| Repo | Role |
|---|---|
| `yashasraj2324/multi_agent_research_system` (public) | The pipeline and `demo_api/`. Runs on the Space. |
| `yashasraj2324/Multi-Agent-ui` (private) | The Next.js front end. Runs on Vercel. |

No API key is ever stored in either repo. Keys go into each host's secret settings.

> **What was and was not tested before you deploy.** Everything below was written and checked in a sandbox
> with no Azure or Tavily keys and no Docker daemon. The API, the proxy, the quota and the UI were tested
> end to end with the keyless fake pipeline. The real orchestrator was run through `demo_api` with its model
> calls stubbed. The Dockerfile's dependency steps were reproduced in a clean Python 3.11 venv, but **the image
> itself was never built**, and **no real Azure/Tavily run has happened**. Section 6 is how you do that run.

---

## 0. Before you start

1. **The backend code must be on GitHub.** The Space builds by cloning this repo, so `demo/`, `demo_api/`
   and `deploy/` must be on a pushed branch. For now that is `dev` (the Dockerfile has `ARG REPO_REF=dev`).
   **After you merge `dev` into `main`, change `ARG REPO_REF=dev` to `ARG REPO_REF=main`** (or a commit SHA) and push the Space repo again.
2. **Generate two secrets** (any long random strings; keep them out of git and chat):

   ```bash
   openssl rand -hex 32   # BACKEND_SECRET
   openssl rand -hex 32   # QUOTA_SECRET
   ```

   `BACKEND_SECRET` must be identical on the Space and on Vercel. `QUOTA_SECRET` is only on Vercel.
3. Pick an access code if you want one (for recruiters you have told personally). It is optional.
   If `DEMO_ACCESS_CODE` is unset, unlocking is switched off completely. There is no default code.

## 1. Cap the spend on Azure first

In-memory limits reset when the Space restarts, so the real backstop is on Azure. Do this before the link
is public.

- On the Azure OpenAI **deployment**, set the tokens-per-minute quota low. This is the only setting that
  actually stops spend.
- Add a cost **budget with alerts** in Azure Cost Management. Budgets email you; they do **not** stop usage.
- Tavily: check the plan's monthly credit limit. When it runs out, search returns errors and runs fail.

## 2. Hugging Face Space (the API)

1. Create a Space: <https://huggingface.co/new-space> → SDK **Docker** → template **Blank** → **Public**.
   (A private Space cannot be called from Vercel without extra auth. The `BACKEND_SECRET` is what protects it.)
2. Put the two files from `deploy/hf-space/` into the Space repo:

   ```bash
   git clone https://huggingface.co/spaces/<your-hf-username>/<space-name> mars-api
   cp deploy/hf-space/Dockerfile deploy/hf-space/README.md mars-api/
   cd mars-api
   git add . && git commit -m "Add demo API Dockerfile" && git push
   ```

   Git asks for your Hugging Face username and an access token with **write** access as the password.
3. In the Space → **Settings → Variables and secrets**, add these as **Secrets**:

   | Secret | Value |
   |---|---|
   | `AZURE_OPENAI_ENDPOINT` | `https://<resource>.openai.azure.com` |
   | `AZURE_OPENAI_API_KEY` | your Azure key |
   | `AZURE_OPENAI_DEPLOYMENT` | your deployment name (default `gpt-4o`) |
   | `TAVILY_API_KEY` | your Tavily key |
   | `BACKEND_SECRET` | the value you generated |

   and these as **Variables** (optional):

   | Variable | Default | Meaning |
   |---|---|---|
   | `DEMO_DAILY_REPORTS` | 15 | Live reports per day for all visitors together. Set after section 6. |
   | `DEMO_MAX_CONCURRENT` | 1 | Reports running at once. |
   | `AZURE_OPENAI_API_VERSION` | `2024-02-01` | Only if your deployment needs another. |

   Do **not** set `MONGO_URL`. Without it, session memory stays in the process, which is what you want.
   Do **not** set `DEMO_FAKE`.
4. The Space builds and starts. Pin the build to a commit by changing `ARG REPO_REF=dev` (later `main`) in the Dockerfile to a
   full commit SHA, so a later push to the branch does not change a running demo unexpectedly.
5. Check it. The URL is `https://<your-hf-username>-<space-name>.hf.space`.

   ```bash
   curl https://<your-hf-username>-<space-name>.hf.space/health
   # {"ok":true,"runsLeftToday":15}

   curl -s -o /dev/null -w '%{http_code}\n' -X POST https://<your-hf-username>-<space-name>.hf.space/research \
     -H 'content-type: application/json' -d '{"question":"test question here please"}'
   # 401  (no secret, so it must refuse)
   ```

**Free Spaces sleep when idle.** The first request after a sleep gets a loading page, not JSON. The web app turns
that into "The research service is waking up. Wait about a minute and run it again." Open `/health` yourself a
minute before you show the demo to someone. Check Hugging Face's current rules for how long a free Space may
sit idle and how much memory it gets; they change.

## 3. Vercel (the front end)

1. <https://vercel.com/new> → import `yashasraj2324/Multi-Agent-ui` (grant Vercel's GitHub app access to that private
   repo). Framework: Next.js (detected). Vercel uses `bun` because of `bun.lock`.
2. Before the first deploy, add **Environment Variables** (Production):

   | Variable | Value |
   |---|---|
   | `BACKEND_URL` | `https://<your-hf-username>-<space-name>.hf.space` (no trailing slash) |
   | `BACKEND_SECRET` | same value as on the Space |
   | `QUOTA_SECRET` | the second value you generated (16+ characters, required) |
   | `DEMO_ACCESS_CODE` | optional. Leave unset to switch unlocking off |
   | `DEMO_FREE_RUNS` | optional, default `1` |
   | `DEMO_UNLOCKED_RUNS` | optional, default `10` (total runs once unlocked, including the free one) |

   If `BACKEND_URL`, `BACKEND_SECRET` or `QUOTA_SECRET` is missing, the page loads, the sample works, and live runs
   answer "Live runs are not set up on this server yet."
3. Deploy, then open the site and check: the sample opens; a live run streams; after the free run the limit panel appears.
4. **Function duration.** `app/api/research/route.ts` sets `maxDuration = 300` (seconds). The repo's own eval
   (README, 10 runs, a different deployment, 4+ subagents) averaged about 6 minutes with a maximum of about 7.5. If a
   real run on your setup takes longer than the limit, Vercel ends the stream and the visitor sees a failed run.
   Vercel's per-plan limits change, so read the current "Configuring maximum duration" / Functions limits pages
   rather than trusting this file. If your plan allows more, raise the number in that route file (it must be a plain
   literal). Section 6 tells you whether you need to.
   **If runs are longer than any limit your plan offers**, host the Next.js app on a normal Node host next to the API
   (`bun install && bun run build && bun run start`, with the same environment variables) instead of Vercel
   serverless.

## 4. How a visitor is limited

| Layer | Where | Resets | Purpose |
|---|---|---|---|
| Per browser: `DEMO_FREE_RUNS` / `DEMO_UNLOCKED_RUNS` | signed cookie on the Next.js side | when the visitor clears cookies, or after 7 days | fairness, not security |
| Access-code tries: 5 per browser, 10 per IP per 15 min | cookie + in-memory per instance | cookie, restart | slows guessing |
| Daily cap `DEMO_DAILY_REPORTS` and one run at a time | the API process | UTC midnight or restart | **the real guard** |
| Tokens per minute / budget on the Azure deployment | Azure | n/a | the final backstop |

A run is counted when the backend accepts it, not when it finishes. A run refused because the service is busy,
asleep or at its cap is not counted.

**Kill switch:** set `DEMO_DAILY_REPORTS=0` on the Space (it restarts). Every live run then answers "Today's live
runs are used up" and the samples keep working.

## 5. Updating

- Backend change: push to GitHub, then change `REPO_REF` in the Space's Dockerfile (or restart the Space if it
  follows a branch) and push the Space repo.
- New sample report: replace `output/sample_report.md`, then regenerate the UI file:

  ```bash
  python -m demo.export_sample ../Multi-Agent-ui/lib/samples.ts
  ```

- Rotating a secret: change it in both hosts' settings, then redeploy Vercel and restart the Space. Secrets are never in the repos.

## 6. First real run: measure before you announce

Do this once with the live site (or the API directly) and write the numbers down.

1. Run one report with a question of your choice. Note the wall-clock time from click to finished report.
2. Read token usage from the Azure OpenAI metrics (Monitoring → Metrics → processed prompt/completion tokens)
   for that window, or from Logfire if you turned it on. The 306K-token figure in older notes comes from earlier
   runs and was not measured for this 3-subagent setup.
3. Multiply by your own per-token prices to get cost per report, then set `DEMO_DAILY_REPORTS` so
   `reports × cost` is a number you are comfortable losing in a day.
4. Compare the run time with the Vercel function limit from step 3.4. If it is close or over, act before announcing the link.

## 7. Known gaps

- Follow-up questions are not offered in the demo (a follow-up can trigger a full run).
- Closing the tab stops the page, but **the API keeps running the report** to the end; it cannot be cancelled mid-run.
- The activity log only shows what the pipeline reports as it runs. Saved samples have no log and no timings
  because the saved file does not contain any.
- The "Critique" stage scores the finished draft. It does not re-open each cited page to verify the claim.
- The per-visitor limit can be reset by clearing cookies. That is why the daily cap and Azure limit exist.
- If the repo `Multi-Agent-ui` is ever made public, first confirm no secrets are in its git history (it was not scanned).
