# PressVisionLoop — Speaker Notes
**Presenters:** Tran Minh Cuong · Gurupriya Sridhar
**Date:** August 2026

---

## D01 — Cover

**What's on screen:** ANDRITZ logo, PressVisionLoop title, presenter names, date.

**Say this:**
Good morning / afternoon everyone. Today we want to share two things — what we built over the last two weeks to make PressVisionLoop deliverable to the client, and a walkthrough of the full customer journey the product supports. We will keep it practical and show real numbers throughout.

---

## D02 — Part 1 divider

**What's on screen:** "Part 1 of 2 — Packaging for C# / .NET 4.8"

**Say this:**
Part one is about delivery engineering. The challenge was straightforward to state but non-trivial to solve: PressVisionLoop was a Docker and Linux application, and the client's world is Windows with no Docker, no Python, and no Node. We had two weeks to bridge that gap without rewriting the product. Here is what we did.

---

## D03 — The problem: two incompatible worlds

**What's on screen:** Two columns — our stack (Python, Node, Docker, Linux) vs the client's world (a .exe, Windows, nothing preinstalled).

**Say this:**
On the left is what we had — Python 3.11, Node 22, docker compose, Linux containers, a reverse proxy. On the right is what the client has — a Windows machine managed by IT, no Docker, no container runtime, and an expectation that software arrives as an executable they can run. These two worlds are genuinely incompatible. The question was how to cross that gap without porting the application.

---

## D04 — The approach: wrap, don't rewrite

**What's on screen:** The sidecar/supervisor pattern — a thin C# wrapper around the frozen Python app.

**Say this:**
The answer was: don't port it, wrap it. Not one line of detection logic was touched. Instead we freeze the Python application exactly as it is and build a thin .NET 4.8 supervisor in C# that knows how to start it, watch it, and stop it. The Python app has no idea it is running inside a Windows delivery package. This is the key architectural decision that made two weeks realistic.

---

## D05 — M1: the frozen backend

**What's on screen:** Milestone 1 — PyInstaller onedir, pvl-backend.exe, no Python needed.

**Say this:**
The first milestone was freezing the backend. We use PyInstaller to bundle the entire Python application — FastAPI, DINOv2, PyTorch, SQLAlchemy, Alembic, all of it — into a single folder with one executable. The target machine never sees a Python interpreter. The frozen bundle is 669 MB, starts in under two seconds, and passed a ten-item checklist green twice in a row from a clean rebuild. One notable finding: Windows Defender flags PyInstaller output as suspicious — a known false positive — which is why the code-signing certificate is on the critical path.

---

## D06 — M2: the frontend as a replaceable slot

**What's on screen:** Milestone 2 — frontend slot, portable Node, runtime API_URL, config-only swap.

**Say this:**
Milestone two was the frontend. Rather than hard-wiring the Next.js UI into the package, we designed it as a replaceable slot. The client can keep our UI, replace it with their own, or run with no UI at all — by editing one line in the config file. No rebuild required, no recompilation. We also discovered and fixed a pre-existing bug where the German default locale caused an infinite redirect loop in production builds — something that was invisible in development.

---

## D07 — M3: pvl.exe, the thin controller

**What's on screen:** Eight commands — serve, stop, status, doctor, seed, validate, smoke, db.

**Say this:**
Milestone three was the controller — pvl.exe, written in C# targeting .NET Framework 4.8 which ships with every modern Windows machine. It has eight commands. Serve starts everything. Stop shuts it down gracefully, with a force-kill escalation if the backend ignores the shutdown signal. Status tells you what is running and whether it is healthy. Doctor runs fifteen diagnostics and can bundle everything into a zip for support. The others handle seeding data, running the validation loop, and database migrations. The whole thing is under four hundred kilobytes.

---

## D08 — M4: the Postgres harness and the FK that wasn't there

**What's on screen:** Milestone 4 — zip assembled, Postgres harness, 14/14 green, fk_active_version fix.

**Say this:**
Milestone four was assembling and testing the delivery zip against a real PostgreSQL 16 database. The harness unpacks the zip into a fresh temp directory and drives it end-to-end — upgrade the schema, seed data, serve, validate, stop. Fourteen checks, green twice from a freshly assembled zip. And this is where we found something important: the foreign key constraint on the active model version pointer was silently missing on Postgres. SQLite happened to enforce it because of a limitation in its own ALTER TABLE support. On Postgres it was simply never there. We added a new migration to fix it — for both fresh installs and existing databases.

---

## D09 — M5: verification — what ships, what remains

**What's on screen:** Verification table — CI workflow, Windows checklist results, what is pending.

**Say this:**
Milestone five is verification. The CI examiner workflow is written and pushed — it runs the full harness on a clean GitHub Actions Windows machine against a zip you supply by URL. It is waiting for GitHub Actions to be enabled on the repository, which needs one setting change from the repo owner. The Windows confirmation checklist is four out of five green — the one deferred item is a manual Ctrl+C test which will be done on the clean-machine acceptance run. What remains before final release is the code-signing certificate from IT, which is now the critical path.

---

## D10 — Architecture overview

**What's on screen:** Full architecture diagram — browser, frontend Node process, pvl-backend.exe, PostgreSQL.

**Say this:**
Here is the full picture. The browser connects to the frontend over plain HTTP — localhost for a single-machine install, or the plant LAN for a shared one. The frontend is a Node process running the Next.js standalone build. It forwards API calls to pvl-backend.exe which runs FastAPI with DINOv2 and Alembic. The only external prerequisite is PostgreSQL 16, installed by the client's IT team. pvl.exe sits above all of this as the supervisor — it starts, monitors, and stops the child processes.

---

## D11 — Key numbers

**What's on screen:** Measured numbers — 302 MB packed, 786 MB unpacked, 1.6s startup, 14/14 harness.

**Say this:**
Every number here came from a checklist run recorded in the project log — not estimated. The delivery zip is 302 megabytes packed, 786 unpacked. The backend starts in 1.6 seconds on a warm run. The harness passed 14 out of 14 checks twice in a row from a freshly assembled zip. Five milestones, built and verified in two weeks. That closes part one.

---

## D12 — Part 2 divider

**What's on screen:** "Part 2 of 2 — The Customer Journey"

**Say this:**
Part two is about what the operator actually does with the product. We will walk through five journeys — teaching the system a new part, running live checks, giving feedback, changing over between part types, and monitoring quality — and be clear about which parts are fully built today and which are planned.

---

## D13 — The customer problem

**What's on screen:** Quality control — defects slip past human inspection, false alarms stop the line.

**Say this:**
The problem the product solves is this: surface and structural defects on pressed metal parts slip past human visual inspection — but an over-eager detector is just as expensive, because a false alarm stops the production line. The business metric is not accuracy in the abstract — it is precision. Catching every real defect while keeping false alarms low. Human inspection has a ceiling on both speed and consistency. PressVisionLoop is designed to raise that ceiling.

---

## D14 — Anlernen (teach-in)

**What's on screen:** Teach-in journey — upload images, 70/30 split, iteration loop, hold-out gate, freeze.

**Say this:**
The first journey is teaching the system a new part type. The operator uploads images of good and bad parts — no code, no configuration, just pictures. The system splits them 70/30 for training and validation, runs the detection loop, and improves iteration by iteration. A hold-out gate decides whether the result is good enough to be frozen as a model version. The operator sets the target accuracy; the system works toward it. Once frozen, the version is stored in the model library and available for deployment.

---

## D15 — Prüfen (the check)

**What's on screen:** Check journey — inference times per backend, local vs cloud, latency table.

**Say this:**
The check journey is what happens every time a part comes off the press. A camera captures the image, the backend runs inference, and the result comes back in milliseconds — or seconds, depending on the backend. The fastest option is the local DINOv2 ViT-S model running on CPU, with a median of 53 to 170 milliseconds per image. For customers who need higher accuracy and have a GPU, larger models are available. For customers with specific compliance requirements about data leaving the plant, the fully on-premise options cover that. The result is a green or red signal with a confidence score and, on a defect, bounding boxes showing where.

---

## D16 — Lernschleife (the feedback loop)

**What's on screen:** Feedback matrix — what the model said vs what the operator says, four outcome types.

**Say this:**
The feedback loop is what makes the system improve over time. After each check the operator can confirm or correct the result. There are four cases. A false alarm that the operator marks as unwarranted is the highest-value correction — it directly improves the false positive rate. A confirmed defect from the real line adds a genuine training example. A miss — where the system said OK but the operator found a defect — is the label nobody else could supply. And a correct result adds near-zero training signal, so adopting it just adds bulk. The system is designed to learn from the cases that matter, not from everything.

---

## D17 — Produktwechsel (changeover)

**What's on screen:** Changeover journey — scan barcode/QR, resolve part number, pick model version, activate.

**Say this:**
When the press switches to a different part type, the operator scans a barcode or QR code on the tool or the part. The system resolves the part number to a project, picks the right model version — pinned version first, then the newest validated one, then the newest unvalidated with a visible warning — and activates it. The changeover is logged for audit purposes. The whole process takes seconds and requires no manual configuration. If no suitable model exists for the scanned part, the system refuses rather than silently running the wrong model.

---

## D18 — Qualitäts-Monitor

**What's on screen:** Monitoring — 7/30/90-day view, per project, per model version, two deliberately different numbers.

**Say this:**
The monitoring journey is for the quality manager. The dashboard shows detection performance over 7, 30, and 90 days — per project and per model version. We deliberately show two numbers that are easy to conflate: the detection rate and the false alarm rate. They are shown separately so the comfortable number can never be mistaken for the honest one. Trends over time show whether a model is degrading — which can happen as part geometry drifts with tool wear — and whether the feedback loop is working.

---

## D19 — Deployment options

**What's on screen:** Four backends compared — local DINOv2, Gemini, vllm, Ollama. On-premise vs cloud, latency, data residency.

**Say this:**
There are four deployment options depending on the customer's constraints. The local DINOv2 backend runs fully on-premise with no data leaving the plant — this is the default for customers with strict data residency requirements and the option that ships in the delivery package. For customers who want higher accuracy and are comfortable with cloud, the Gemini backend uses Google's vision model. For customers who want a large vision model fully on-premise and have a GPU, vllm or Ollama with Qwen2.5-VL are supported. The choice is a one-line config change.

---

## D20 — The full journey in one diagram

**What's on screen:** End-to-end flow — Anlernen → freeze → Produktwechsel → Prüfen → Lernschleife → Qualitäts-Monitor → back to Anlernen.

**Say this:**
Here is the complete picture in one diagram. The operator teaches the system a new part, the model is frozen and versioned, a tool scan activates the right version at the press, every part is checked, the operator's feedback feeds the next training cycle, and the quality manager monitors the trend over time. It is a closed loop. The system gets better the more it is used — as long as the feedback is honest. That is the product. Thank you.

---

## Thank You slide

**What's on screen:** ANDRITZ logo, "Thank You", presenter names, PressVisionLoop, August 2026.

**Say this:**
Thank you for your time. We are happy to take questions — on the delivery architecture, the customer journey, or anything else. If you want to see the product running, we can arrange a demo on the delivery zip directly.

---
