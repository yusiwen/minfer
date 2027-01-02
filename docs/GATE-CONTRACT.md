# The gate contract

> **Scope**: what a *gate* is in this repository, and the five rules this
> campaign learned the hard way. A gate is any test whose verdict is a claim
> about the engine — "this path ran", "this value is right", "this is not
> slower" — as opposed to a test that pins a pure function's output. This
> document is the **one home** for those rules: [`AGENTS.md`](https://github.com/yusiwen/minfer/blob/master/AGENTS.md)
> carries only the point-of-use facts (the command, the wrapper's default, the
> current dated counts) and points here.
>
> The rules are stated once, here. The per-ticket **records** that produced them
> live in [`ARCHITECTURE-EXECUTION-PLAN.md`](./ARCHITECTURE-EXECUTION-PLAN.md),
> [`CUDA-BACKEND-DESIGN.md`](./CUDA-BACKEND-DESIGN.md) and
> [`BUILD.md`](./BUILD.md), and are linked as precedent rather than restated.
> Reading a record is how you check a rule against the instance it came from;
> this page is what you apply while writing the next gate.

## 1. Assert the value, not a relation between two code paths

A gate that compares mode A against mode B is blind to any fault the two modes
**share**. Ask what the assertion would do if the implementation were wrong in
the same way on both sides. If the answer is "pass", the gate needs a value arm.

**Precedent.** `cuda_map_window_matches_the_span_over_the_same_rows` swept
`f32`/`f16`/`q8_0` and compared each mode against another. Dropping the Q8_0 block
base in `kv4` left it green, because both sides of the comparison read the
same wrong base. A single-row arm that compares the window against the
**dequantized cell** was added and catches it (mutation-checked, [#87], recorded
in [`ARCHITECTURE-EXECUTION-PLAN.md`](./ARCHITECTURE-EXECUTION-PLAN.md) §"All
three acceptance gates, mutation-checked"). Rules 1 and 2 are a pair: the
control arm below makes a relative assertion meaningful, and this rule is what
makes an absolute one necessary.

**Apply it.** Every device value gate should include one arm whose expected
value is computed independently of the path under test: a dequantized reference,
a scalar oracle or a pinned literal. A mode-vs-mode comparison is the fast arm,
never the only arm.

The isolation instance of this rule is [#173]: a gate that compared two
snapshots of a **process-global** timing table was replaced by exact values read
from a per-scheduler sink, because a concurrent execution could move the
relation (record: [`ARCHITECTURE-EXECUTION-PLAN.md`](./ARCHITECTURE-EXECUTION-PLAN.md)
§"#173"). The device twin is [#185]: the F5 "host stalls removed" gate read the
process-wide `cuda::stream_sync_count()` and now reads the `CudaBackend`'s own
counter, because a concurrent device test's syncs landed inside the delta (4160
vs 728 in the run that exposed it). Rule 1 is about a shared *code path*. A
shared *destination* is the same hazard, and a value read from an owned table is
immune to it.

**The orphaned-entry-point instance ([#218], [#223]).** A gate must exercise the
**production entry point**, never a test-only helper that mirrors it. [#218] found
that the [#145] gate `cuda_prefill_smem_optin_covers_every_launchable_instantiation`
called `gemm_prefill_smem_init` — an eager startup sweep whose `CudaState::try_new`
call site [#188] had quietly deleted. The helper still worked, so the gate stayed
green while **production performed no such opt-in at all**. The dead-code pass
then annotated the orphan `#[cfg_attr(not(test), allow(dead_code))]` instead of
asking why a production-looking function had no production caller. A mirrored
helper is the same hazard as rule 1's shared code path: the gate and the
production path can be wrong *together*, and the mirror is what makes it look
certified. Ask of every gate: **is the function it calls reachable from a
production entry point?** If the answer is a test-only sweep, the gate's claim is
about the sweep, not the engine. Either drive the real entry point (the [#218]
gates drive `gemm_smem_optin` through a real forward and through the production
launcher), or rename the gate so its claim states the mirror it tests. The campaign
corollary: a dead-code diagnostic that `allow`s a test-reachable production-looking
item is a **question deferred**, not a warning silenced.

That question has two legitimate answers. Deleting the item is one. [#223] took
the other and restored the production call: `CudaState::try_new` drives the eager
pre-warm again, through the *same* per-instantiation cache the launcher reads, so
the attribute is set before any `CudaBackend` (the only holder of a capture
window) can exist. Annotating the item without answering the question is neither.

**The unrun-configuration instance ([#332]).** A gate is only as wide as the code
its configuration actually compiles. `scripts/check_dead_code_oracle.py` judges
liveness by stripping every `allow(dead_code)` and reading rustc. On Linux it can
say nothing about a `#[cfg(target_os = "macos")]` module, and a run that reported
"0 additions" there would be read as coverage of code it never compiled. The
checker therefore carries the platform as an explicit configuration (`--config
macos`), refuses it by name on a non-Mac host, and records the state in the
manifest: `macos = "unjudged"` while no measurement exists, a verdict *absent* and
never a pass. Since it was **run on a Mac 2026-10-09** (`macbook (macOS
27.0.1, Apple M4 Pro)`, 42 items, 0 additions after seeding the set), the manifest
records the judged `[[macos]]` section instead. The list of configurations is part
of a gate's claim: adding one is how a blind spot closes, and the marker is how a
not-yet-run one stays visible until someone runs it.

### Corollary — the dead-code annotation rules

`AGENTS.md` Core Convention 5 states the one-line rule; this section is the full
contract. It moved here from `AGENTS.md`, which keeps the point-of-use line and
links back.

**The non-test build is warning-free, and gated.** `crates/minfer-cli/src/main.rs` carries `#![cfg_attr(not(test), deny(warnings))]`, so any new warning fails `cargo build --release` on every platform; the same warning also fails the bin half of `cargo test --release`, which all three build jobs exercise. PR #216 cleared the 40-diagnostic dead-code backlog, and this gate keeps it cleared. The `not(test)` scope is deliberate: the test build's own warnings (unused locals and imports inside test code) are a separate, tracked cleanup, not part of this gate. When code is only reachable in some configuration, silence it at the item with `#[cfg_attr(<cfg>, allow(dead_code))]` and say why; never widen the crate-level gate. The `<cfg>` must name the configuration in which the item is unused: `not(feature = "cuda")` for a device-only reader, `not(test)` for a test-only one. It must never be a blanket `not(test)` when the real gate is a feature ([#243](https://github.com/yusiwen/minfer/issues/243)). A genuinely test-only item names the consuming test (or the feature `cfg`) in that note. An item that **looks** like production code and has no production caller is not silenced but *asked about*: why is there no caller? Its own comment can claim a caller that a later cleanup deleted while the annotation kept the build green (the #218 orphan, answered in #223). A deliberately retained **deferred** item (a variant, dtype or field the data model can express but no architecture constructs yet) says in its note **what would construct or read it**: a CLI spelling, a kernel, an architecture. Then "kept for the vocabulary" is a statement about the design, not a restatement of the lint ([#244](https://github.com/yusiwen/minfer/issues/244)). Both halves of that convention are mechanical since [#254](https://github.com/yusiwen/minfer/issues/254). `scripts/check_dead_code_annotations.py` (CI `check-docs`) rejects a bare `allow` and an annotation without a reason. The stripped oracle `scripts/check_dead_code_oracle.py` (last step of `test-linux-cpu` / `build-linux-cuda`) fails when a new `allow` hides an item rustc reports once every annotation is stripped. Its baseline is `scripts/dead-code-baseline.toml`, beside this checker per ADR-0024; an addition to it is a decision made in the same PR. The oracle's third configuration, `--config macos`, is the plain `cargo check --release` run on a Mac, refused on any other host ([#332](https://github.com/yusiwen/minfer/issues/332)). Those two jobs are skipped when the change classifier finds no code change ([#457](https://github.com/yusiwen/minfer/issues/457); the decision is ADR-0025), and that cannot hide a new annotation. A new `allow(dead_code)` is a *source* change, so the classification runs them; so is a baseline-only edit, because the manifest lives under `scripts/`, which the classifier treats as `rust`.

## 2. A control arm must differ in the property under test

A negative control that an *earlier* check rejects never exercises the check the
gate is about. Construct the control so that only the property under test can
refuse it.

**Precedent.** The q4_K `W_dsc` plane gate ([#165], [#167]) originally used a
`q8_0` payload as its negative. A `q8_0` payload is longer than a q4_K payload,
so the **payload-length** check rejected it before the **type** check ran — the
gate could not see a type-gate bypass. The fix was an **equal-ratio q4_0 arm**:
`q4_0` has q4_K's exact bytes-per-element ratio (`od * (id / 32) * 18` in the
unit test), so only the type gate can refuse it. See
`models::weight_reg::tests::q4k_weights_register_the_dsc_plane_only_under_every_gate`.

**Apply it.** For each condition in a conjunctive rule, ask which *single* arm
can fail only because of that condition. If an earlier check refuses the control
(a length check, an alignment check, an unset flag), the arm is not testing the
condition.

**The degenerate-input instance.** An arm can also fail to differ when the
*fixture* lets the difference cancel, even though the code under test is wrong.
[#186]'s new decode arm compared the packed `int` K dot against the
dequantized-f32 reference, but it stored a **single** KV cell. The softmax then
had one key, so the K score cancelled out of the output entirely, and mutating
the `__dp4a` block base (`elem >> 5` → `elem >> 4`) still passed. The fix is to
make the difference *observable* through the arm's own data: here, two cells read
through an explicit `[0, 2)` span, so the score reaches the softmax weights. Then
the same mutation is red (`max |Δ| = 0.35126442`). This is the same family
as [#145]'s self-clearing assertion: before trusting a control, ask what the
fixture does to the quantity the control is supposed to move, and assert that the
quantity can move at all.

## 3. Every gate needs mutation evidence

Break the thing the gate guards, with the implementation rather than the test,
watch the gate go red, then revert. A gate that has never failed has not been
shown to test anything.

**Precedent.** Five separate gates in this campaign passed for the wrong reason
and were found only by deliberately breaking the implementation: relation-blind
(rule 1), a self-clearing assertion, process-global registry contamination, a
wrong-message assertion, and a wrong-name assertion. The records are in
[`CUDA-BACKEND-DESIGN.md`](./CUDA-BACKEND-DESIGN.md) (the #147, #151, #165
hardening sections each end with a "Mutations" paragraph) and
[`ARCHITECTURE-EXECUTION-PLAN.md`](./ARCHITECTURE-EXECUTION-PLAN.md).

**The seam makes it cheap.** [`src/testfail.rs`](../src/testfail.rs) is the one
failure-injection switch (issue [#171]). One environment variable at the command
line replaces the bespoke mock that each earlier ticket had to write:

| site | chokepoint | what the mutation looks like |
|---|---|---|
| `forward_batch` | `server::chat::guarded_forward_batch` | a panic through the real guard → the 500 path (#151) |
| `alloc_in_pool` | `graph::alloc::GraphAllocator::alloc_in_pool` | the allocation refuses before the pool is touched |
| `execute_node` | `graph::scheduler::BackendScheduler::execute` | the backend dispatch refuses |
| `register_weight` | `models::weight_reg::register_cuda_weight` | the CUDA weight registrar panics |
| `metal_cross_copy` | `graph::metal_backend::MetalBackend::cross_enqueue` | the staging copy's `MTLSharedEvent` signal is suppressed, so phase B's **bounded** wait takes its real timeout branch (#137) |
| `launch:*` / `attr:*` | `src/cuda/kernels/*.cu` (`minfer_launch_ok` / `minfer_smem_optin`) | the **real** CUDA call is driven into failure (#147) |

The matching rule is exact-token and comma-separated
(`MINFER_TEST_CALL_FAIL=forward_batch,launch:gemm_f16_f16`; `all` for every Rust
site). The seam is **off whenever the variable is unset**, which covers CI, every
normal run and the `compute-sanitizer` run; the property is pinned by
`testfail::tests::the_seam_is_off_by_default`. It is **test-only**: a chokepoint
is an ordinary call that returns `Ok` or does nothing in production.

**Scope: the arming thread.** An in-process arm is thread-local
([#619](https://github.com/yusiwen/minfer/issues/619)), so a gate that arms a site
cannot fail a gate on another thread. The parallel harness runs many gates in one
process, and the previous process-global arm did exactly that: the stall gate
armed `forward_batch` and a concurrent `kv_sharing` tick met it inside the real
forward entry, 1 of 12 device runs. `MINFER_TEST_CALL_FAIL` stays the
**out-of-process** lever: a mutation run names a site on the command line and
every thread of that process sees it. There is one decision (`testfail::decides`),
and `InjectionGuard::arm` **never writes the environment**; a gate that wrote it
would recreate the class, which is why `testfail::tests` pins both halves. The
CUDA `launch:*` / `attr:*` sites share that decision (their helper forwards to
it), so a device gate's arm reaches its own thread's launches and no others.

**The observation half.** A gate that must prove a path *executed* cannot read
the path's own answer: a dispatch function naming its branch is self-certifying.
`testfail::note_checked(site)` / `checked(site)` are bumped **by the chokepoint
itself** (the shape #141's vectorized f16 dot needed: `F16_SIMD_PATH_CALLS`,
asserted by `vec_ops::tests::f16_dot_uses_the_vectorized_path`). A gate asserts
that the counter advanced instead of trusting the dispatch's report.

**The work-bound twin (#160).** Rule 4's progress assertion has its own
mutation lever: `MINFER_TEST_TICK` drives `BatchEngine::tick` into one of two
faults. `=wedge` returns from the step without advancing `work_units`, so the
per-step progress assertion fires on the step that wedged the engine. `=spin`
advances the counter but never completes a run, so a counter of *frozen* steps
cannot see it; the spin is caught by a gate's `step_budget`, and in production by
the per-run bound ([#198](https://github.com/yusiwen/minfer/issues/198): a run
with no attributable progress for `RUN_STALL_STEP_LIMIT` work units is answered
and its slot freed). Both arms are read once per process and unset in every
production, CI and default run, exactly like `MINFER_TEST_CALL_FAIL`.

**Honest scope: presence is checkable, truth is not.** A script can require that
a mutation transcript *exists* in a PR body or a record. It cannot check that the
mutation was real, that the gate was the one that failed, or that the revert was
byte-identical. Rule 3 is a discipline, not an enforced property. The durable
part of [#171] is making the experiment one line, because the cost is what made
the discipline get skipped. The machine-checkable half of the sibling rule 5 (a
suite-count consistency check) stays separate, on [#94].

## 4. Bound a gate's runtime by work, not by seconds

A verdict that depends on how fast the machine was at that moment is a verdict
about the machine. Absolute deadlines and single wall-clock ratios both failed
on a loaded box in this campaign.

**Precedent.** [`BUILD.md`](./BUILD.md) §Tests and
[`ARCHITECTURE-EXECUTION-PLAN.md`](./ARCHITECTURE-EXECUTION-PLAN.md) §"#154" /
§"#158" hold the records:

- [#154]: `server_batch_matches_serial_and_is_faster` measured two whole
  workloads once, sequentially, and asserted `t_serial > t_batched`. Under a
  parallel harness the first phase absorbed the start-up wave: **21.20s batched
  vs 9.95s serial = 0.47x** in parallel against **1.50x** serially. It now
  interleaves matched rounds and asserts the **median of the per-round
  `serial/batched` ratios** > 1.0, so a verdict is robust to up to half the
  rounds being disturbed.
- [#158]: `published_metrics_move_as_requests_are_served` bounded a run by
  absolute wall-clock deadlines and asserted the engine had gone idle, so 16
  extra CPU spinners made it panic (**28 passed / 1 failed**). It now bounds
  **work**: `BatchEngine::work_units` must advance on every step that leaves the
  engine busy, plus `step_budget(prompt, max_tokens)`. The same spinner run is
  green, and failure detection went from **120s to 0.18s**.

**Apply it.** Prefer a counted invariant (steps, rows, tokens, work units,
entries walked) over a clock. When a timing relation is unavoidable, use
**interleaved matched rounds** and a **median** (never two sequential sums), fix
the round count in advance, and print every per-round value so a loaded result
is auditable. A process-hang watchdog may keep a generous timeout, but it must
not be a gate's only failure signal.

**[#160] finished the sweep that [#158]'s audit opened.** Every `while engine.busy()`
stepper in the `#[ignore]`d server gates now runs through one shared per-step
`WorkBound` (a progress assertion plus `step_budget`), so a wedge in
`BatchEngine::tick` fails the gating step in seconds instead of hanging the
suite. **[#196] closed the case [#160] could not:** the two gates that drive the
**production** `serve_loop` were outside any in-test bound, because a wedge kept
the loop busy and the test thread never returned. `serve_loop` itself now carries
the same invariant as a production guard. `STALL_STEP_LIMIT` consecutive steps
that left the engine busy without advancing `BatchEngine::work_units` end the
loop, answer every live **and** queued request once with a `500 server_error`, and
move the `minfer_worker_stalled_total` counter. Both gates are therefore
wedge-proof with no test-side deadline, and a wedged server no longer spins at
100% CPU with clients left hanging. The sibling arm, a step that keeps *advancing*
the counter while no run completes, is
[#198](https://github.com/yusiwen/minfer/issues/198): each run carries its own lag
in work units and is answered after `RUN_STALL_STEP_LIMIT` (64) of them, so the
bound is per request instead of global and a **queued** job (which has no run yet)
can never be mistaken for a stalled one. That is what lets the `spin` mutation run
drop its two `--skip`s. The wall-clock bounds that remain are *named* and say at
the call site why each is only a backstop. They are the `serve_loop` feeder's poll
terminator (`FEEDER_POLL_BACKSTOP`, now the last resort for a worker whose
published metrics never settle rather than the only way out of a wedge) and the
two `run_cli` child-process ceilings (1800s for the real-model sessions, 60s for
the no-model registry cases). Those are cross-process hang guards, env-overridable
through `MINFER_CLI_WATCHDOG_SECS`. The mutation seam is `MINFER_TEST_TICK`
(see §3); the dated records and transcripts are [#160] and [#196] in
[`ARCHITECTURE-EXECUTION-PLAN.md`](./ARCHITECTURE-EXECUTION-PLAN.md)
§test-infrastructure.

## 5. A device number carries its date, device and command

A count or a timing without provenance cannot be audited and cannot be
corrected when it drifts.

**Precedent.** The `AGENTS.md` suite counts drifted twice by hand-editing; [#94]
records three instances of the class. The fix is not more diligence but making
every number self-describing.

**Apply it.** Write device and suite numbers as
`<counts>, <device>, <command>, <date>` — for example
`36 passed / 0 failed, dgxspark (aarch64, GB10 sm_121), FEATURES=cuda scripts/real_model_gates.sh, 2026-09-25`.
A number whose command you cannot name is not evidence; delete it rather than
re-state it.

**Name the box absolutely.** A record is read on machines other than the one that
produced it: an agent on an x64 CUDA box reads `AGENTS.md` too. So `box` is the
*machine's own* name, never a relative one: no `this box`, `my machine` or
`local`. The labels in use today are `dgxspark (aarch64, GB10 sm_121)` (the
maintainer's DGX Spark, one physical machine, so its CPU and CUDA rows share the
label) and `x86_64 (CI runner)` (GitHub's runner). A newly used machine gets its
**own** label (its hostname, or another equally stable id, plus the arch/device
that matters for the counts) and its own `[[counts]]` rows. A suffix or a re-used
label would make two machines' numbers indistinguishable. The label is part of
the machine-checked identity: it is the `box` field in
[`scripts/test-baselines.toml`](https://github.com/yusiwen/minfer/blob/master/scripts/test-baselines.toml) and the `--box` argument of
`scripts/check_baselines.py --check-live`, so a rename must move both the manifest
and the prose in the same commit. A box whose name has no manifest row fails
`--check-live` loudly, which is deliberate: a fabricated box must not pass
vacuously.

**CI has no Metal device, so a green macOS job says nothing about the Metal
path.** Measured 2026-10-24 ([#674], PR #675): the hosted `macos-14` runner runs
`cargo test --release` as `666 passed / 13 failed / 50 ignored`, and those 13 are
exactly the device tests. There is **no `MPS:` line in the log at all**, which
means `MTLCreateSystemDefaultDevice()` returned nil before any shader was
compiled: the runner's VM exposes no GPU. The job therefore stays `build-macos`
(compile check only), and the rule for anyone reading it is: *a green
`build-macos` proves the crate and the test target compile, not that a kernel
ran.* The Metal correctness gate is the local run recorded below. A real CI gate
needs a self-hosted runner on a Mac, which [#674] tracks:
[`scripts/install_mac_runner.sh`](../scripts/install_mac_runner.sh) installs the
agent, the per-job ephemeral re-registration and the `caffeinate` wrapper, and no
runner is registered yet, so the record below is still the gate. The same failure
is what produced [#676] (the two unavailability causes now print differently).

**A Metal-path PR must run the whole gate on the Mac, and record it** (#678). The
trigger is path-based and checked by the classifier, not by judgement:
`src/metal/**`, `src/graph/metal_backend.rs`, `src/graph/metal_backend/**`,
`build.rs`, and `src/models/*/graph.rs`. The last one is included because that is
where the fused nodes and their Metal execution arms are decided, which is the
class of change #671/#673 make. For such a range the `Mac verification` section
may **not** be `N/A`, and it must carry the box label, the date, the commit, `cargo test
--release` and the counts; `scripts/mac_gate.sh` runs the gate (build + full suite +
the identity battery when the models are present, wrapped in `caffeinate`, because a
sleeping machine cuts the run in half) and prints the block to paste.
`scripts/check_pr_body.py --metal true` enforces the shape. Shape is the whole
claim: the checker can refuse `N/A` and refuse a record missing the commit, and it
cannot make the numbers true; a reviewer still has to read them.

Model-graph **test** files beside the builder (`src/models/*/graph/tests*/**`, e.g.
`src/models/qwen2/graph/tests/cuda_kv.rs`) are **not** triggers: `build-macos`
compile-checks them, and a test-only edit that changes a Metal expectation (e.g.
`src/models/qwen3/graph/tests.rs`'s `metal_prefill_determinism`) is the
author's or reviewer's call to run `scripts/mac_gate.sh`
([#1179](https://github.com/yusiwen/minfer/issues/1179)). The trigger list above is the
whole list: a path it does not name is not a reason to demand a Mac run.

**The PR body's `Mac verification` section is this rule on the one path CI
cannot run** ([#335]). `build-macos` compiles the crate and — since [#303] — the
test target, but it has no Metal device. On the macOS/Metal path the **Mac-local
run is the evidence**. The template requires the section
([`.github/PULL_REQUEST_TEMPLATE.md`](https://github.com/yusiwen/minfer/blob/master/.github/PULL_REQUEST_TEMPLATE.md),
enforced by the `check-pr-body` job and
[`scripts/check_pr_body.py`](../scripts/check_pr_body.py)), and its content
convention is the one stated above: `<box label> / <date> / <command>` with the
machine's own absolute label, or `N/A — <reason>` when the change touches no
macOS-only file and no shared layer's macOS arm. It is the place where *what was
verified on which box, and what was not* becomes part of the record, the record a
Linux-green PR otherwise lacks. It earns a section rather than a sentence in
someone's memory because the predicate is not confined to `src/metal*`.
`git grep -F 'cfg(target_os = "macos")' -- src/` finds **111 sites in 36 files**
today (the issue that introduced the section measured 35 / 108 on 2026-10-07;
[#299] and [#329] moved the row), and they include shared layers
(`graph/alloc.rs`, `graph/kvcache.rs`, `graph/kvformat.rs`, `graph/scheduler.rs`,
`graph/backend.rs`, `graph/registry.rs`, `graph/fusion.rs`,
`models/weight_reg.rs`, every `models/*/graph*.rs`). The macOS-only assertions no
Linux job executes are the **53** unit tests the current recorded rows differ by
(macOS `541` − aarch64 `488`, `docs/status.toml` 2026-10-07) and **11**
integration tests (macOS `21` − aarch64 `10`, the four
`#![cfg(target_os = "macos")]` binaries in `tests/`), plus the op matrix's Metal column and every performance number. The
checker enforces that the section is *present and filled*; whether it is *true* is
the reviewer's job ([#175]).

## Prose anchors: name the section, not the line range

This is a **documentation convention**, not a sixth gate rule. It belongs here
because `check_doc_line_anchors.py` is the gate it supports, and because the
reason it exists is the gate's own boundary.

A `path:NNN` anchor in the docs is checked for three questions, each of which **fails** the
run: does the file and the line exist; does a backticked *symbol* sitting next to the
anchor still live within ±25 lines of it ([#266]); and is that symbol **inside the cited
range** (rule E, [#339]). The ±25-line window is loose on purpose (a symbol 20 lines away
is a neighbour, not a move), which is why the narrower in-range claim is checked
separately. A symbol that is *in the file but not in the cited range* fails, reported as
`range-miss` in the summary and by `--list` with `[range-miss: …]`. A call-site citation
is not a miss: if the range names the symbol where it is *called*, the identifier is
inside the range and the anchor passes.
A fourth question is asked, as a **note** (`--strict-symbols` promotes it): does the
cited range hold any **code** at all? A locator whose lines are all blank or closing
punctuation (`}`, `);`) slid past the end of a block, which is how a citation such as
`cuda_backend.rs` line 268 (now re-pointed to 560) came to name a lone `}`. It is a note because the heuristic has
honest false positives (a sentence may cite a block's closing brace on purpose) and
because the hard half (the path and line exist; rule E's symbol is inside the range)
already fails. The frozen records are exempt whole, so the note only ever describes a
*live* citation; [#528] swept its population to zero.

Neither test can see a range that still *resolves* but no longer holds the **text** the
citing sentence describes, and that is not a bug to fix with a further rule. Measured
for [#327], **173** anchors carry an adjacent backticked **non-symbol** token, and
**99** of the 144 live ones do not contain that token inside their own range (69 % of
the population). The tokens are mostly code expressions (`ins[1][t].to_bits() as
usize`, `nt >= 9`) or fragments of a *neighbouring* quoted sentence, never the claim.
Even the narrowest useful spelling ("≥2 pure-lowercase words") leaves one hit: an anchor
citing `build.rs` for `` `ar rcs` `` that no longer held it. That one *was* a real
drift, which is the point: the detectable subset is a coincidence, not a rule. Rule E is
the *symbol* half of that question, where the adjacent token is mechanical; the
non-symbol half stays a convention.

**Which documents this reads** is discoverable since [#522]: every tracked `*.md` in the
repository, minus the entries in `scripts/markdown-scope.toml`. That file is a ledger
beside `scripts/docset.py` that excuses a whole *document* with a reason (today the four
`experiments/**` records, whose probe-run citations a maintainer keeps as written;
`docs/SOURCE-LAYOUT-PLAN.md` §6.4 owns that classification). The checker's in-script
`FROZEN` is the other shape: it exempts a single *anchor* in a document that is otherwise
read. Both ratchet: a ledger pattern matching no file fails, and a `FROZEN` pattern that
covers no current failure fails. Every run prints the census (`N scanned + M excluded
= T file(s)`) and fails when the walk cannot account for every tracked `*.md`. Before
#522 the set was `docs/**` plus `AGENTS.md`, which is how four anchors citing the
*deleted* `src/models/qwen2/forward.rs` sat unread in
`experiments/cuda/CUDA_GRAPH_PROGRESS.md`, one directory above the gate. The same scope
drives `check_docs_links.py`, so a dead relative link in `.github/`, `viz/` or the root
`README.md` fails too.

So the convention is:

- **A prose anchor points at a section heading.** Cite the heading by name and
  number (`docs/COMPUTE-GRAPH-DESIGN.md` §7.3 "In-place execution and the
  aliasing rule") next to the range, so a reader who lands on the wrong text has
  a stable second locator. A heading rename is a visible edit; a 200-line insert
  is not.
- **Prefer a symbol anchor where one exists.** `check_doc_line_anchors.py` rule C
  is the one content-aware test that is mechanical: put the backticked symbol
  next to the anchor and the checker follows it through a move. A bare range is
  the fallback, not the default.
- **A symbol anchor's range must hold that symbol** (rule E). Write the symbol
  *and* cite the lines that contain it. A definition citation starts **at** the
  definition, and a `NNN-MMM` range must not start hundreds of lines early. A
  trailing `()` is part of the token, so `` `metal_available()` `` is checked
  like `` `metal_available` ``. If the sentence is about a *call*, cite the call
  site; the identifier is there too. When neither is possible, cite a section
  heading (the bullet above) rather than a range that holds something else.
- **A range that quotes prose is the weakest form.** Do not backtick the quoted
  words to "make them checkable": the adjacency rule was written for identifiers,
  and applying it to prose judges the neighbouring sentence (measured above).
- **A test citation is a path, not a phrase.** Write the whole path
  (`testfail::tests::the_matcher_is_exact_and_comma_separated`, never "the matcher
  test"): rule G resolves the last segment to a `fn` or a `mod`, and a phrase is
  invisible to every gate. That is how #219's second item survived: it named a
  matcher that #171 had moved, with no `path:NNN` in the sentence.

Rule E shipped as a **note** from [#339] to [#371] because of what a failure would have
cost then *and* because it does not catch the whole class. Measured on `7991218`, **79**
non-frozen anchors carried an adjacent backticked symbol whose identifier was not inside
their own range. The count is **84** with the trailing `()` stripped; 46 cited a
`NNN-MMM` range and 38 a single line, and 81 of the 84 hold the identifier in the target
file at all. They spanned 18 docs: 21 in `13-decode-loop-graph-reuse.md`, 12 in
`cuda_tutorial/02-minimal-cuda.md`, 11 in `14-metal-backend.md` and 7 in
`ARCHITECTURE-ROADMAP.md`. **26** of the 84 lived in walkthrough docs that state the
revision their lines were verified against (`lines verified at commit e7fa0da`), where
re-pointing the anchor would falsify the record, the same reason the `FROZEN` set
exists. [#371] re-pointed all 81 — the revision-pinned docs included, whose claim was
re-stated at that PR's base rather than frozen — and **promoted the rule**: a range miss
fails the plain `check-docs` run, and `--strict-symbols` promotes only the two
heuristic classes (``symbol-far`` / ``symbol-foreign``). Two of the three anchors [#339]
was filed for are *invisible* to the rule. `:256` cited `metal_backend.rs:` for
`execute_node`, a range that **does** contain the definition at 843 (containment cannot
see a range that starts 527 lines early), and `:586`'s `synchronize` anchor carries no
adjacent symbol at all (`` `self.submit_pending()` `` is not an identifier), so no
adjacency rule can reach it. Both were re-pointed by hand in the [#339] PR, as was the
`()` (`:526` cites `metal_backend.rs:` now). What remains of the class is its **other
half**: a range that carries no symbol at all, so no adjacency rule can see whether it
still holds the text its sentence describes. That bare-range sweep is [#336] and
[#356].

The remaining bare ranges are a tracked sweep, not a silent one: **878** of the
955 resolved anchors are bare ranges across 33 docs (`docs/cuda_tutorial/**` alone
carries 276), and converting them is its own ticket.

### The drift rule: re-point by the map, in the same PR

Rule C follows a symbol through a move, but a bare range has nothing to follow. A
commit that inserts a line in an anchored file leaves every anchor below it
*resolving* and *wrong*. That is the gap
[`scripts/check_anchor_drift.py`](../scripts/check_anchor_drift.py) ([#344]) closes,
and it runs in `check-docs` on `pull_request` events. It diffs `HEAD` against the
PR's **merge base** (`git diff -U0 origin/<base_ref>...HEAD`, which is why that
job's `fetch-depth: 0` is load-bearing twice), reduces each file to its hunks, and
compares the base revision's anchors with the head tree's. Anchors are paired on
the doc line with its numbers normalised, so a re-pointed line still pairs. That is
[PR #343]'s own proof (`":NNN" -> ":N"` multisets identical) applied per line:

- the pair does **not** carry the mapped numbers → **stale**, printed as
  `doc:line → target:old (now new)`, exit 1;
- a cited *endpoint* was deleted by the range, so the map has no image for it →
  **ambiguous**: reported with the reason, never guessed, and promoted to a
  failure by `--strict`;
- the range never touched the target, or the doc already carries the mapped
  numbers → silent.

The rule for a PR author is therefore: **moving a line in an anchored file obliges
you to re-point every anchor into it, by the mapped delta, in the same PR**. The
cheapest way to need that less often is rule C above, a symbol anchor the map cannot
strand. The gate exists because the rule was missed twice in one round:
[#329]'s dispatch change moved **7** anchors off by one (docs 07 and 14), and
[#299]'s weight accounting moved **69** across eight docs by 1–3. Both were caught
by a hand-written old→new line map, which is exactly what the gate replaces, and
which it beats. Re-run over [#299]'s range, the gate named **73**: the 69 the
re-point commit fixed plus **4 it missed**. Those four are cited here by the revision
that carried them, not by a live anchor. The PR that added this section re-pointed
all of them, so the four doc lines that held the stale numbers now hold the corrected
ones: line 98 and line 452 of `docs/ARCHITECTURE-ROADMAP.md`, line 56 of
`docs/SOURCE-LAYOUT-PLAN.md` and line 705 of
`docs/inference_e2e_walkthrough/03-model-dispatch-weights.md`, where the cited
`graph/alloc.rs` range moved from `134-137` to `135-138`. Read that line at
`506b26c` to see the defect; read it today to see the fix.

Two boundaries are deliberate. A base anchor whose doc line was rewritten *beyond*
its numbers is not compared: the author touched that line, and pairing it would be a
guess. `--list` prints it as `not compared`, so "why did this pass?" has an answer.
The `FROZEN` set above is the *same* set in both modes: a record frozen against a past
revision is not drift. The other boundary, a bare `:NNN` continuation, is no longer a
blind spot: it is rule D below.

### A bare `:NNN` continuation attaches to the anchor before it

A citation often names a file once and then a second range beside it:

```
`docs/ARCHITECTURE-ROADMAP.md:NNN` … `graph/alloc.rs:NNN`, `:MMM`
```

The `:MMM` is a **bare continuation**: a backticked span whose whole content is `:NNN`
or `:NNN-MMM`. `ANCHOR` requires a `path.ext`, so before [#355] **neither**
`check_doc_line_anchors.py` nor `check_anchor_drift.py` could see it. A re-point that
fixed the visible `graph/alloc.rs:NNN` left `:MMM` behind, silently. That is not
hypothetical: it is how [#347]'s seven rows survived `387fe91` and `da7a35a`, and
`check_anchor_drift.py` reported green over each. (The numbers are placeholders: this
page states the rule, it does not cite a revision, so it carries no live anchor for the
gates to keep re-pointing.)

The convention, stated once here and implemented as rule D:

- **A bare continuation attaches to the nearest *preceding* `path.ext:NNN` match on the
  same doc line.** "Nearest preceding" is exact: the window is **one doc line**, the
  direction is **backwards only**, and the nearest earlier anchor wins. A line carrying
  two path anchors and two continuations therefore attaches each number to the anchor
  immediately before it, not to the first one on the line. The continuation is then
  resolved and range-checked against **that** file, exactly like a written `path:NNN`,
  and the drift gate maps it through that file's hunks in the same way. A stranded
  continuation is `doc:line (bare continuation) → path:old (now new)`, exit 1.
- **A continuation that follows no anchor on its line stays silent.** So does one that
  comes *before* every anchor on its line, and one whose path anchor is itself
  external, ambiguous or frozen. The rule is syntactic, so the silent class is not a
  guess about intent: nothing on the line names the file, and attaching to the nearest
  anchor in *either* direction is wrong where it is not empty. Measured on `f754ee3`,
  the two standalone `:1289-1321` spans in `docs/ARCHITECTURE-ROADMAP.md` (its line 204
  and its line 619) each continue a file named on the *previous* line, while the anchor
  that follows on their own line names `metal_backend.rs`. A forward window would fail
  both, naming the wrong file, and the backward one has nothing to attach to.
- **The window is the line, not the paragraph or the table cell.** Measured on
  `f754ee3` with the issue's criterion, the docs carry **58** bare continuations on
  anchor-carrying lines: **38** resolve, **11** were out of range (the visible path
  anchor had been re-pointed by the [#261]/[#263] split and the continuation left at
  its pre-split absolute number; fixed in the [#355] PR), **2** are in the frozen
  `docs/ARCHITECTURE-EXECUTION-PLAN.md`, and **7** are silent by the two rules above.
  The `FROZEN` exemption covers bare continuations exactly as it covers path anchors.
  **[#367] swept this class:** the seven silent spans were re-written in the explicit
  form (five live citations, the two in the frozen `docs/ARCHITECTURE-EXECUTION-PLAN.md`
  left under that exemption), so the **live silent count is 0**. The checker's own counts
  moved with it: `unattached` 93 → 89 and `checked` 1045 → 1051, because a written path is
  an anchor the gates can see. What stays silent is not a citation: this page's own
  §"Prose anchors" illustrates the rule with the two doc-line numbers of the [#339] rows,
  and the frozen `docs/ARCHITECTURE-EXECUTION-PLAN.md` keeps its two under the exemption
  above. Writing a path is the whole fix; none of them would become a citation by a wider
  window.
- **Prefer the explicit form when the two citations are in *different* files.** The
  rule attaches the number to the nearest anchor, not to the file the sentence meant:
  `03-kernels-elementwise.md`'s ``(`src/cuda/methods.rs:NNN`, launch at `:MMM`)`` meant
  the launcher that the [#262] split moved to
  `src/cuda/methods/prefill_f16.rs`, so the fix names that file. **The explicit form is
  what [#367] chose for the residual**: widening the window to the paragraph or the table
  cell was rejected, because a *forward* window is exactly wrong in the case that
  motivated the rule. The two standalone 1289-1321 spans in
  `docs/ARCHITECTURE-ROADMAP.md` continue a file named on the *previous* line, while the
  anchor that follows on their own line names `metal_backend.rs`. [#336] is the
  neighbouring sweep: bare ranges that carry no symbol at all, so no rule can see whether
  they still hold the text their sentence describes.

The convention for the *content* of a range is unchanged from §"Prose anchors" above: a
heading or a symbol is still the stable locator, and a bare range is still the fallback.

## Counts: state structure, not a derived number

This is the other convention the doc gates cannot enforce. `check_doc_line_anchors.py` proves that
a `path:NNN` resolves and that the backticked symbol still sits in it, and nothing checks that a
quoted line count is still that count. A derived count is true for one merge and wrong for the
next, so it decays into exactly the claim a reader cannot verify and a reviewer cannot see fail.

[#636] is the evidence, and it is the second round. [#219] corrected these numbers on 2026-10-04.
At `8c14286` (2026-10-20) the index's tree size was 27% low, the walkthrough's `src/cuda.rs` count
was short by 2 lines, its `cuda_backend.rs` count by 170, and §7.1 still named a test count from
before the suite split. The doc gates ran on the PRs that made those corrections, and none could
see any of it.

So:

- **State structure, not size.** "18 `src/cuda/methods/*.rs` family files", "11
  `tests/<topic>.rs` files", "`common.cuh` + 17 translation units" are facts about the shape: they
  move only when the shape moves, and a move is a visible edit.
- **A count that is the point of a record carries its commit.** A survey, a baseline, a
  measurement is a snapshot, and a snapshot names the revision it measured — the shape
  `docs/TEST-BASELINES.md` already uses. Live prose does not quote one.
- **An index is the worst place for a number.** `AGENTS.md` is loaded into every session and read
  before anything else: a size there is a claim repeated thousands of times and re-measured never.

**The half a checker can do.** `scripts/check_doc_counts.py` (#641, extended by #700) fails a claim
that names no revision: a repository path next to a line count, a bare "N lines of Rust" / "N LOC" /
"~Nk LOC", a line count of 1,000 or more that names no path at all (written beside a file count, or as a
hyphenated compound), or an "N test functions". A stamp is accepted on the claim's own line or a
neighbour, and the document's header is accepted as well, because the walkthrough pages have opened
with a `Code:` block ending `lines verified at commit <sha>` since #266. A header stamp makes the
whole page a snapshot of that revision. The checker cannot check that the number is *right*; it
checks that the sentence says which tree it is right about. The ledger beside it
(`scripts/doc-counts.toml`, ADR-0023) is the escape hatch and ratchets both ways: an entry that
exempts no claim fails. It held no entry when the checker landed (all 62 claims then stamped). The
path-free arm measured 15 claims more on adoption: 14 already stamped or header-stamped, and one
ledgered. That one is the llama.cpp analysis, whose counts date a foreign tree this repository does
not pin.

## Transcriptions: include the source, don't copy it

The same failure as a stale number, one layer down: a fenced listing that opens with a comment
naming a source file is a **transcription claim**, and it is right only until the file changes.
#219 corrected one such copy's text and #645 converted it. #647 found the next one already wrong:
it quoted a Q6_K branch that had moved into `models/weight_reg.rs`.

The fix is mechanical, because mdBook 0.4.37 supports anchor includes: wrap the source block in
`// ANCHOR: <name>` / `// ANCHOR_END: <name>` and write

    ```rust
    \{{#include ../../src/…:name}}
    ```

in the page. The leading `\` is mdBook's escape. Without it the preprocessor runs this *example*
too and fails on a file that does not exist
([#780](https://github.com/yusiwen/minfer/issues/780)).

Use `include`, not `rustdoc_include`: in mdBook 0.4.37 `rustdoc_include` **ignores** the `:anchor`
and `:start:end` modifiers and renders the whole file inside a doctest wrapper. Measured on
2026-12-07 at `2e56524`, the two `rustdoc_include` blocks on chapter 15 had grown to 1,067 lines and
~49 KB each. Plain `include` resolves the anchor and renders only that range.
`scripts/check_figures.py` used to claim every plain include for figures. Since #912 it owns SVG
includes only, and a `.rs` include is checked for existence but not wrapped in a `<figure>`.

The included text is the file's own bytes, so a rename, a reorder or a rewrite appears in the book
without anyone re-copying it. A renamed **anchor**, however, is *not* a build failure in mdBook
0.4.37: it silently renders nothing (measured in #911: the block vanished, the build stayed green).
A migration to includes therefore needs an include-anchor gate; until #911 lands one, a new include
must be verified by hand.

`scripts/check_doc_includes.py` (#911) is that gate. It reads every unescaped `{{#include}}`, resolves
the path relative to the page, and requires `:name` to be a complete `// ANCHOR: name` /
`// ANCHOR_END: name` pair in the target, or `:start[:end]` to satisfy
`1 <= start <= end <= lines`. An image include is left to `check_figures.py` (existence only here).
The escaped `\{{#include ...}}` is documentation, not a directive. It exists because the failure it
guards is silent: a refactor that renames an anchor removes the listing from the page, and no
existing gate, including the book build, says a word.

That half was quiet until [#780](https://github.com/yusiwen/minfer/issues/780). mdBook 0.4.37 reports
an unresolvable include as an `[ERROR]` line on stderr, leaves the directive in the rendered page,
and still exits **0**, so the exit code alone proved nothing. `scripts/build_book.sh` now captures
the build's output, prints it, and exits non-zero when the log holds any `[ERROR]` line. Its message
names the usual cause (an unresolvable include) and the escape that keeps an *example* from becoming
one. The mutation that proves it: append `\{{#include ../../src/does-not-exist.rs}}` to any page; the
script exits 1 and quotes mdBook's line, and removing the line makes the same command exit 0 with no
`[ERROR]` in the log.

`scripts/check_doc_code_copies.py` (#647; content comparison #906; ledger retired in #911) verifies
**every** transcription claim. The block and the file it names are tokenized (comments and
whitespace removed), and the block's tokens must occur in order in the source. That tolerates
re-wrapping and reworded comments, but not a renamed identifier or a changed literal. A
`...` / `/* … */` line splits the block into independently-checked pieces. A diagram or deliberate
paraphrase opts out with `(illustrative)` on its claim line, and the opt-out is visible in review.

There is deliberately no migration ledger any more. #647's count-based ledger tracked the hand
copies as they were converted. Once #906 made every claim content-checked, the ledger had no
unverified subject left, and #911 found that the remaining 61 blocks are curated excerpts (teaching
annotations and multi-file composites) that a `{{#include}}` cannot reproduce without moving lines
or losing the annotations. Keeping them verified is the safer end state. A literal copy should still
become an include with `:anchor` (an `// ANCHOR:` pair) or a `:start:end` span. The checker cannot
make a *wrong* listing right, but it makes the copy impossible to keep by accident.

## Citations: a hash that does not resolve is history, and the document says so

**The walkthrough's `Lines verified at `<hash>`` pins are repaired automatically.**
They name the commit a chapter's `path:NNN` references were verified against. A pin written against a
**branch head** stops resolving the moment the PR is rebase- or squash-merged, which cost a one-line
follow-up PR on every merge that moved a pinned source file (four times in #955). The `Repoint pins`
workflow (`.github/workflows/repoint-pins.yml`) now runs
`scripts/repoint_unreachable_pins.py --apply` on every push to `master`. For each pin whose commit is
unreachable it finds the **reachable commit with the same tree** (the merged twin of the rewritten
commit), rewrites the pin to it, and commits and pushes as the Actions bot. Because a rebase-merge
with `--delete-branch` removes the head branch server-side, the workflow also fetches
`refs/pull/*/head` ([#1197](https://github.com/yusiwen/minfer/issues/1197)): GitHub keeps every PR's
head commit there after the merge, so the pre-merge object the pin names is in the clone and the
tree-twin lookup can run. A pin that still cannot be resolved is **left alone and reported**: the
script exits 1 and names the case. `object not in clone` means the commit is absent; fetch the
pre-merge ref. `has no reachable tree-twin` means the commit exists, but no commit reachable from
HEAD carries its tree. The human decision therefore stays with a human. It scans the same chapter
headers `check_doc_pins.py` judges and imports its pin grammar
([#1140](https://github.com/yusiwen/minfer/issues/1140), [#1163](https://github.com/yusiwen/minfer/issues/1163)):
the phrase is case-insensitive, and a sentence wrapped across blockquote lines is one pin, so a pin
the checker accepts cannot escape the bot. The hash is rewritten in place, keeping the sentence's
capitalization and wrapping. Its `--selftest` covers canonical, lowercase, wrapped, against-commit,
object-absent and untwinnable pins, and runs in `check-docs`.

The third locator class, after `path:NNN` and a relative link, is a backticked commit hash. Neither
checker sees one, so [#443](https://github.com/yusiwen/minfer/issues/443)'s rule (no document cites
a commit `git cat-file -t` cannot resolve) held only as a convention.
[#683](https://github.com/yusiwen/minfer/issues/683) swept the tree and found four violations, and
[#685](https://github.com/yusiwen/minfer/pull/685) repaired them. The class is not small: measured
2026-10-31 at `master` `24626ad`, of 936 backticked hash-like tokens in the 260 documents the gates
read, **129 are unresolvable in 58 distinct hashes**. Every one is legitimate: a pre-rewrite label
kept as history, an amended-away twin the record already narrates, or a llama.cpp hash from another
repository. A bare probe would raise 129 failures and be switched off inside a week, which is
[ADR-0027](adr/0027-a-citation-is-dated-too.md)'s finding one token class over.

**"Unresolvable" means HEAD cannot reach it, not that this clone lacks the object.** A checkout that
has amended or rebased keeps the discarded commits, so `git cat-file -t` resolves 14 citations in
10 hashes that a fresh clone cannot; these are the amended-away twins the CUDA records already call
unresolvable. Existence alone would be green locally and red in CI. The ancestry rule
`scripts/check_status.py` applies to its baseline commits is the same fix here.

So the class a document may keep is declared, in one of two places:

- **The ledger.** `scripts/doc-hashes.toml` pins a hash with a `kind` (`foreign` | `pre-rewrite`),
  the `source` it comes from and a reason. One entry per hash, never per line: a line number drifts
  on any edit above it, and the same hash is cited from up to ten documents.
- **The block marker.** One standalone comment, `<!-- doc-hashes: history -->`, declares that the
  block **below it** (the next run of non-blank lines, one paragraph or one table) keeps
  unresolvable hashes as history. It is invisible in the book, and it excuses an **unresolvable**
  hash only: a hash that resolves is a locator, and no marker may exempt it. The scope is one block
  on purpose (ADR-0065). A document-wide marker would let a mistyped current hash hide anywhere in
  the record, which is the defect #685 had to fix in prose ("every hash here is history" in a file
  that also cites current commits). A label inside a **list item** cannot carry a marker without
  splitting the list, so it goes in the ledger instead.

`scripts/check_doc_hashes.py` (#684) is the gate, and its refusals are the ledger's ratchet. An
unresolvable hash with neither a marker above its block nor an entry fails, naming the file, line
and hash. An entry no document cites any more fails. An entry whose hash resolves now fails, because
it is not history any more. A marker that covers nothing, or sits above no block, fails. A tree it
cannot judge (no git, not a work tree, a shallow clone where an absent object may never have been
fetched) exits 2 rather than passing.

<!-- doc-hashes: history -->

**Bench-fixture comments are read too ([#1155]).** `scripts/bench_cells/*.toml` are run recipes,
not documents, so the markdown scope never saw them. Yet their `#` comments make the same kind of
claim: a fixture header cites the commit a window was pre-registered at or compared against. The
checker therefore reads every `scripts/bench_cells/*.toml` comment as a second scope: a **bare**
7-40 hex token (the fixtures do not backtick every hash), with two non-locators excluded by rule.
One is a segment of a `GPU-<uuid>` device id; the other is a digest immediately followed by an
ellipsis (`…` / `...`) on a `sha256` / `binary` line (a truncated artifact checksum). A fixture
comment has no block marker, so an unresolvable locator there is either repaired to its **merged
tree-twin** (the rebase's rewritten twin, same tree) or pinned in the shared ledger. A citation only a
fixture makes keeps its ledger entry from going stale. #1155 was the reason: the #1148 and #851
pre-registrations had kept the pre-merge labels `1795926` and `cbb219f`, and the two #1074 fixtures
name the pre-merge #1068 artifact `minfer-1068-45cf462`. The first two were repointed to `77819d4` and
`02642f4`; the third is pinned as `pre-rewrite` (record
[230](./cuda_optimization_steps/230-fixture-comment-hash-gate.md)). The other non-markdown ledgers
keep their own gates (`scripts/status.toml` has `check_status.py`, `scripts/test-baselines.toml` has
`check_baselines.py`); the bench-fixture comments are the one non-markdown class this gate owns.

It proves existence, never correctness: a hash that resolves may still be the wrong commit for the
sentence, exactly as `check_doc_counts.py` can prove a number's stamp but not its value.

## Writing the next gate — checklist

1. What **value** does it assert, and how is that value computed independently
   of the path under test? (rule 1)
2. Is the function the gate calls reachable from a **production entry point** —
   or is the claim about a test-only mirror? (rule 1, the [#218] instance)
3. Which **single arm** can fail only because of the property under test, and
   is it refused by an earlier check? (rule 2)
4. What is the **mutation** — which implementation line do you break, and does
   the transcript show *this* gate going red? Use
   `MINFER_TEST_CALL_FAIL=<site>`; if the counter is what certifies the run,
   `testfail::note_checked` it too. (rule 3)
5. Is the runtime bounded by **work**? If not, are the rounds interleaved and
   the assertion on a median that prints its inputs? (rule 4)
6. Does every number in the PR body carry its **date, device and command**?
   (rule 5 — on a macOS/Metal change that is the `Mac verification` line)

## How the shape is enforced

The facts rules 3 and 5 ask a PR to state in prose have a mechanical floor, and
so does the Mac record of §5. The PR body is rendered from
[`.github/PULL_REQUEST_TEMPLATE.md`](https://github.com/yusiwen/minfer/blob/master/.github/PULL_REQUEST_TEMPLATE.md), and
[`scripts/check_pr_body.py`](../scripts/check_pr_body.py) refuses a body whose
required headings are missing or whose three checked sections — `Bar named
before measuring`, `Mutation evidence` and `Mac verification` — are empty or
left at their template placeholder (a stated `N/A — <reason>` is filled). The
`check-pr-body` job in [`ci.yml`](../.github/workflows/ci.yml) runs it on
`pull_request` events only, after the checker's own `--selftest` cases. It reads
the body through `env:`, so it needs no token and works on a fork PR ([#175],
[#335]). This is the shape, not the rules: the rules stay stated once, above.

**The ADR question rides the same body, and it is the one section whose *need* is
computed.** `scripts/adr-governs.toml` binds each ADR to the surfaces it governs: a `path`, or a
`symbol` meaning the identifier's **definition sites** under `src/`. `scripts/classify_changes.py`
reads it. A range that touches a governed surface reports
`decision_surface=true`, an `ADR question` line on stderr and an `adr_question=` line on stdout,
naming the decision (`ADR-0011 governs src/graph/registry.rs — backend ids are appended, never
renumbered`). The body checker quotes that line into its failure, so the message says which
decision is at stake instead of saying that one might be. `check_adr.py` validates the ledger: the
ADR exists and is not superseded, exactly one of `path`/`symbol` is set, a path exists, and a symbol
is defined somewhere. It also prints how many ADRs bind no code surface, because partial coverage is
a fact, not an omission (ADR-0040). When the question is true, the body must answer on one line:
`ADR: NNNN` (this implements that decision), `ADR: supersedes NNNN`, or `ADR: none — <reason>`.
`check-pr-body` refuses a missing line, a bare `none` and a bare word. The trigger list is short on
purpose ([ADR-0023](adr/0023-the-machine-ledgers-live-beside-their-checkers.md)): a question asked
of routine work is answered with a reflex, and a reflex is not a decision. The fail-safe asks it
too: a range the classifier cannot read counts as a decision surface, exactly as it counts as
`rust`. Presence, not truth, holds here as everywhere: the checker can force the sentence, never
its contents.

**The `Doc impact` section is the ninth heading, and the second whose need is computed.** A
sentence can resolve, carry a current number, and still describe code that changed. That is the one
class no checker can read (#643). So `scripts/classify_changes.py` also reports `doc_cited=true`
when a live document anchors into a file the range changes (fail-safe `true` for a range it cannot
read); `scripts/doc_impact.py` prints the candidates (`doc:line — §heading → target`); and
`check_pr_body.py` then requires a filled `## Doc impact`
section: re-read and still true, updated in this PR, or `N/A — <reason>`. The report is a
convenience; the body section is the gate, and it proves only that the author looked, never that
they were right. A changed file no document anchors into asks nothing, which is the point: the
question is about the prose that cites the change, not about every PR.

### The doc gates (`check-docs`)

Moved here from `AGENTS.md`, which keeps the two-line pointer.

**Doc status is machine-checked.** Two ledgers, each beside the checker that reads it
(ADR-0023): [`scripts/status.toml`](https://github.com/yusiwen/minfer/blob/master/scripts/status.toml)
is the source of truth for the plan's phase counters / `next:` sentence / baseline commits / §11
sequencing marks, and
[`scripts/test-baselines.toml`](https://github.com/yusiwen/minfer/blob/master/scripts/test-baselines.toml)
for the suite counts in [`TEST-BASELINES.md`](./TEST-BASELINES.md). `scripts/check_status.py --check`
and `scripts/check_baselines.py --check` (CI `check-docs`) fail when the prose disagrees, naming the
file, line and both values: edit the ledger, not a counter. The suite ledger's one live-checkable row
is compared against the real `cargo test` log by `scripts/check_baselines.py --check-live` in
`test-linux-cpu`. The change classifier keeps that job running whenever the ledger moves, while a
docs-only change skips it (ADR-0025). The same job runs `scripts/build_book.sh` (pinned mdBook
0.4.37), then four checkers that read the two halves of "the book is correct". The book build is
**runnable outside CI** and should be run there when a change touches the book:
`nix develop -c scripts/build_book.sh`. The devShell ships the same mdBook, so the rendered book is
the one the site ships (`docs/BUILD.md` §"The devShell"). A shell where that fails with
`nix: command not found` has no devShell, not no mdBook: find the binary before recording the gate
as unrunnable. The first checker is `scripts/check_figures.py`, which lints every figure in
`docs/figures/` (theme palette, geometry, the include/caption shape, the character allowlist, the
wrapper-CSS wiring), with its own fixture suite in
`scripts/check_figures_tests.py`. `scripts/check_docs_links.py` fails on a relative link whose target does not
exist **in the checkout**, and deliberately on nothing else. `scripts/check_book_links.py` (#515)
reads the *rendered* `book/` instead: every relative `href`/`src` must resolve, every `#fragment` must
be an `id=` in the page it points at, and a link the reader cannot follow is reported with the document
it came from and why it died. The gap it closes is the one the build cannot. mdBook publishes a
chapter named `README.md` as `index.html` while the `.md`→`.html` rewrite keeps the basename, drops a
`docs/**.md` that `SUMMARY.md` does not name (no page, no copied source), and renders a SUMMARY entry
whose file is gone as an empty *draft* page. All three exit 0, and all three were green here for
315 links over 81 distinct targets before the gate found them.
[#516](https://github.com/yusiwen/minfer/issues/516) re-pointed every one, and
`scripts/book-links.toml` is empty again. `scripts/check_book_coverage.py` (#515) closes the other
direction, on the file set rather than the links: every `docs/**.md` is a chapter or an entry in
`scripts/book-coverage.toml` with a reason, no entry covers nothing, and no SUMMARY entry names a file
that is missing or lives outside the book's `src/`. Both book ledgers sit beside their checker
(ADR-0023), and both are ratchets (an entry that stops covering something fails), so the known-dead
set can only shrink. Then `scripts/check_doc_line_anchors.py` (#266) fails on a `path:NNN` anchor
whose file or line is gone, and, when the anchor names a backticked symbol, on a symbol that has left
the file it points at. A bare `:NNN` continuation attaches to the nearest *preceding* `path:NNN` on
its own doc line and is resolved and range-checked against that file the same way, while one that
follows no anchor on its line stays silent (#355). A doc-cited `…::tests::…` path must name a `fn` or
a `mod` that exists under `src/` or `tests/` (rule G), the one locator class that carries no
`path:NNN` at all, and the shape that let #219's item 2 name a matcher #171 had moved. It proves the
identifier exists, never that the test still asserts the claim. The historical records whose anchors
cite a pre-split revision are frozen inside it, one reason apiece, and an exemption that no longer
covers a failure fails too. `scripts/check_doc_counts.py` (#641) then carries the half no anchor can:
a derived count in a live document must name the revision it measured, or the claim fails. A number
is the one claim a gate cannot verify for truth (§"Counts"). Its ledger
(`scripts/doc-counts.toml`) is the escape hatch, ratcheted both ways and empty today.
`scripts/check_doc_hashes.py` (#684) then covers the last locator class (§"Citations"): a backticked
commit hash must resolve to a commit **HEAD can reach**, or be pinned in `scripts/doc-hashes.toml`
with a source and a reason, or sit in a block that declares its unresolvable hashes are history.
Both exemptions ratchet, and a tree it cannot judge (no git, a shallow clone) fails rather than
passing. `scripts/check_doc_pins.py` (#896) dates the *page* rather than a locator: every chapter of
`docs/inference_e2e_walkthrough/` must state the revision its lines were verified against, that
revision must resolve, and no `src/` or `crates/` file the chapter cites may have moved since. It
exists because the series drifted three times between #524 and #896 while every locator gate stayed
green. A pin older than the code it describes is the one failure the three locator gates cannot see.
Re-verifying the chapter and moving the pin is the fix; a shallow clone exits 2, not 0.
`scripts/check_doc_citations.py` (#906) owns the prose locators the anchor grammar cannot parse —
`` `path` LNNN ``, a prose `line NNN`, and the spaced `` `path` `:NNN` ``. Each is attached to the
nearest repository path on its own line, else in its paragraph, else in its section. A locator with
no path in scope fails unless its document is deferred in `scripts/doc-citations.toml` with an exact
count, which self-revokes when the migration lands. A locator whose adjacent symbol is outside its
cited range fails (`symbol-out-of-range` / `symbol-moved`). The two checkers are disjoint by
construction: the anchor grammar owns adjacency, this one owns the prose forms, and a `path:NNN` is
never reported here (its selftest asserts it), so no token is judged twice.
Resolving is not pointing, so the same job runs `scripts/check_anchor_drift.py` (#344) on
`pull_request`. It diffs `HEAD` against the PR's merge base (`origin/<base_ref>...HEAD`, the second
reason the checkout is `fetch-depth: 0`), maps every anchored file's old→new lines, and fails an
anchor the range moved without re-pointing. It names the anchor `doc:line → target:old (now new)`,
and for a bare continuation `doc:line (bare continuation) → target:old (now new)`. A cited line the
range *deleted* has no image in the map, so it is reported for a human instead of guessed, and the
same `FROZEN` set exempts the same records. On a push to the default branch the same checker diffs
against the event's pre-push tip (`github.event.before`), which is the only way to see the
*combination* of two PRs that each passed against their own base. A force-push has no linear ancestor,
so a guard fails loudly naming both SHAs instead of building a map that cannot exist. It named
**73** anchors over #299's range: the 69 its re-point commit fixed plus 4 it missed. It also runs
`scripts/check_f6_fixtures.py` (#205), which checks the shape of the F6 fixture manifest
`tests/fixtures/f6-fixtures.json`, cross-checks every `~/.cache/minfer/f6-src/…` fixture the source
tree names against it (and every `.gguf` path a recorded producer command names), pins each command's
shape and classifies it with `--regenerate --dry-run` (#345 re-runs one and re-records what it
produced), and whose `--selftest` proves a tampered copy is refused by name and digest. The byte half
runs where the cache exists, in the F6 gates themselves. It also runs
`scripts/check_support_matrix.py` (#519), which keeps the one *capability* table honest: it derives
the AVX2 quant dots from `src/quants/` and fails when
[`docs/SUPPORT-MATRIX.md`](./SUPPORT-MATRIX.md)'s AVX2 column disagrees either way. That is the
column that had marked Q5_0 as SIMD while only Q4_0, Q8_0 and the three K-quants had kernels.
`scripts/check_adr.py` also reads the **maps** (#539): every design document's
`## Decisions governing this document` ([ADR-0028](adr/0028-a-map-lists-what-the-contract-depends-on.md))
must list ADRs that exist, link them at their real filenames, and carry at least one entry. Every ADR
must be listed by some document's map or recorded in `scripts/adr-map-exclusions.toml` with a reason;
that ledger currently holds the six ADRs which govern no document's contract (five process decisions
about the machinery, and one superseded). Both directions ratchet: an exclusion whose ADR *is* mapped
fails, an entry that is not an ADR fails, and a map entry naming a missing or renamed ADR fails. The
map is the only index from a contract back to the decision behind it, and until #539 nothing checked
it.

`scripts/check_env_vars.py` (#521, strengthened by #531)
enumerates what the engine reads and requires a **home** for each. `scripts/env-vars.toml` maps every
`MINFER_*` name passed to `env::var` in the non-test source either to the file that documents it or
to `[internal]` with a reason. For a documented knob, the checker opens the file, requires it to be a
live document rather than one of the dated records, and requires it to *name* the knob. For an
entry marked internal, the checker fails if any live document does name it, so the exemption must
stay necessary. Both tables ratchet, and a knob in neither is reported with the source file that reads it.
That is how `MINFER_N_BATCH` (read and printed at every server start) was found. The ledger's own
totals line states the counts, and the checker *compares* it with what it just counted rather than
trusting it (the `check_baselines.py` pattern, where the prose carries the number and the code holds
the source of truth). A missing line is a failure too, so the comparison cannot be dropped by
deleting a comment. It needed that: between #531 and
[#628](https://github.com/yusiwen/minfer/issues/628) the line trailed the code by one knob
(`MINFER_QUEUE_MAX`), because it was the only place the counts lived and nothing recomputed them.
Since Phase 2 ([#805](https://github.com/yusiwen/minfer/issues/805)) the source-facing checks read
**both packages**: `check_env_vars.py` scans `src/` and every `crates/*/src/`, `check_source_layout.py`
runs once per crate root, `check_doc_line_anchors.py` indexes symbols under `crates/` as well as `src/`,
`check_adr.py` finds a governed symbol in either tree, and `check_dead_code_annotations.py` walks both.
Each of them was silently blind to the new package the moment it existed, and each failed loudly in
the same PR that moved the code. That is the property to keep: a gate may not go quiet because a path
moved.

And the job also runs three audits that are pure and offline like the rest:
`scripts/check_agents_size.py` (the cap on `AGENTS.md`), `scripts/check_source_layout.py` (the test-file
and module-declaration rules) and `scripts/check_cuda_launch_returns.py` (every CUDA launch reads its
own error and carries an injection lever, #162). **Open doc debt** is the
[open `documentation` issues](https://github.com/yusiwen/minfer/issues?q=is%3Aopen+label%3Adocumentation):
the label is the list, so a closed ticket cannot linger here.
[#62](https://github.com/yusiwen/minfer/issues/62)
(`docs/USAGE.md` after the elastic partition) is **closed**
([#506](https://github.com/yusiwen/minfer/issues/506)), and so are its three follow-ups
([#503](https://github.com/yusiwen/minfer/issues/503)–[#505](https://github.com/yusiwen/minfer/issues/505))
and [#510](https://github.com/yusiwen/minfer/issues/510) (two hand-copied `Backend` trait sketches,
closed by [#514](https://github.com/yusiwen/minfer/pull/514)). A number written here is a claim
nothing re-checks, which is how all four outlived their tickets. Test health was
[#82](https://github.com/yusiwen/minfer/issues/82), **closed**. A finding from a gate run belongs in
the records too: a red baseline makes every later gate run ambiguous.

## Honest scope

This document is a contract, not a linter. Nothing in CI parses this page: rules 1, 2 and 4 are
review discipline, and rule 3's *truth* is unverifiable by construction. What the repository does
enforce is the concrete part: the seam is off by default under a CI-covered test,
`check_docs_links.py` keeps this page reachable, the per-ticket records keep the instances
auditable, and the `check-pr-body` job requires the checked facts (the two gate sections and the Mac
record) to be *present* in the PR body, never to be true (§"How the shape is enforced"). Treat the
rules as the questions a reviewer must be able to answer from the PR, not as property tests.

<!-- Issue references, linked once so the text above stays readable. -->
[#87]: https://github.com/yusiwen/minfer/issues/87
[#94]: https://github.com/yusiwen/minfer/issues/94
[#154]: https://github.com/yusiwen/minfer/issues/154
[#158]: https://github.com/yusiwen/minfer/issues/158
[#160]: https://github.com/yusiwen/minfer/issues/160
[#196]: https://github.com/yusiwen/minfer/issues/196
[#165]: https://github.com/yusiwen/minfer/issues/165
[#167]: https://github.com/yusiwen/minfer/issues/167
[#171]: https://github.com/yusiwen/minfer/issues/171
[#173]: https://github.com/yusiwen/minfer/issues/173
[#185]: https://github.com/yusiwen/minfer/issues/185
[#175]: https://github.com/yusiwen/minfer/issues/175
[#186]: https://github.com/yusiwen/minfer/issues/186
[#145]: https://github.com/yusiwen/minfer/issues/145
[#188]: https://github.com/yusiwen/minfer/issues/188
[#218]: https://github.com/yusiwen/minfer/issues/218
[#223]: https://github.com/yusiwen/minfer/issues/223
[#261]: https://github.com/yusiwen/minfer/issues/261
[#262]: https://github.com/yusiwen/minfer/issues/262
[#263]: https://github.com/yusiwen/minfer/issues/263
[#266]: https://github.com/yusiwen/minfer/issues/266
[#327]: https://github.com/yusiwen/minfer/issues/327
[#299]: https://github.com/yusiwen/minfer/issues/299
[#303]: https://github.com/yusiwen/minfer/issues/303
[#329]: https://github.com/yusiwen/minfer/issues/329
[#332]: https://github.com/yusiwen/minfer/issues/332
[#335]: https://github.com/yusiwen/minfer/issues/335
[#336]: https://github.com/yusiwen/minfer/issues/336
[#367]: https://github.com/yusiwen/minfer/issues/367
[#344]: https://github.com/yusiwen/minfer/issues/344
[#347]: https://github.com/yusiwen/minfer/issues/347
[#355]: https://github.com/yusiwen/minfer/issues/355
[#339]: https://github.com/yusiwen/minfer/issues/339
[#356]: https://github.com/yusiwen/minfer/issues/356
[#371]: https://github.com/yusiwen/minfer/issues/371
[#219]: https://github.com/yusiwen/minfer/issues/219
[#636]: https://github.com/yusiwen/minfer/issues/636
[PR #343]: https://github.com/yusiwen/minfer/pull/343

## Decisions governing this document

This page is the *current contract*; the decisions behind it are frozen in the ADR corpus:
- [ADR-0010](adr/0010-the-identity-gate-bitwise-by-default.md) — The identity gate: bitwise by default, a named tolerance class otherwise
- [ADR-0023](adr/0023-the-machine-ledgers-live-beside-their-checkers.md) — The machine ledgers live beside their checkers
- [ADR-0024](adr/0024-a-machine-read-record-is-not-book-content.md) — A machine-read record is not book content
- [ADR-0025](adr/0025-a-docs-only-change-skips-the-compilers.md) — A docs-only change runs the docs gate, not the compilers
- [ADR-0039](adr/0039-the-corpus-is-entered-through-a-question-at-pr-time.md) — The corpus is entered through a question at PR time, and its maps are checked
- [ADR-0040](adr/0040-a-decision-is-bound-to-the-surfaces-it-governs.md) — A decision is bound to the surfaces it governs, so the question names it
- [ADR-0064](adr/0064-a-hash-that-does-not-resolve-is-history-only-where-the-document-says-so.md) — A hash that does not resolve is history only where the document or the ledger says so
- [ADR-0065](adr/0065-the-hash-marker-covers-the-block-below-it-not-the-document.md) — The hash marker covers the block below it, not the document
