import { createScene, clip, travel, aperture } from "./scene.js";

const root = document.getElementById("mm-yam-warmup");
const loading = document.getElementById("loading");
async function boot() {
  loading.hidden = false;
  const response = await fetch(new URL("./yam.bin", import.meta.url));
  if (!response.ok) throw new Error("Model unavailable");
  const buffer = await response.arrayBuffer();
  const { min, max } = Math;
  const el = (key) => root.querySelector("#mg-" + key);
  const main = root.querySelector(".mm-main");
  const canvas = el("robot");
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const panel = root.querySelector(".panel"),
    streams = root.querySelector(".streams");
  const scene = createScene(buffer, { root, canvas, el, streams, panel });
  const { studio } = scene;
  const draw = (t) => scene.draw(t, phase, notice, layoutNow());
  loading.hidden = true;
  root.hidden = false;

  // The practice study and every revision live in memory for this visit only.
  const coach = el("coach"),
    tip = el("tip"),
    mode = () => el("method").value;
  const name = (s) => (s === "async" ? "Async" : "Serial");
  const lanes = Array.from(root.querySelectorAll(".manimux-chunk-lane"));
  const emptyLanes = lanes.map((x) => x.innerHTML);
  const actionTitle = root.querySelector(".manimux-chunk-title span");
  const causeInputs = Array.from(el("causes").querySelectorAll('input[type="checkbox"]'));
  const methods = ["serial", "async"],
    layouts = ["near", "far"],
    records = [];
  const speed = 6000;
  let phase = "setup",
    study = false,
    guide = true,
    explaining = false,
    notice = "",
    focus = null,
    drag = null,
    current = null;
  let duration = 0,
    elapsed = 0,
    cursor = 0,
    started = 0,
    frame = 0,
    tick = 0,
    pausedOnce = false,
    score = null,
    sequence = 0;
  let lastChoice = null,
    lastSaved = null,
    selected = null,
    previousTally = 0;
  let editTaught = false,
    oldLabel = "",
    warmClock = 0,
    warmTimer = 0,
    warmCount = 0,
    requests = [],
    backendWarm = false;
  const spark = el("spark"),
    latency = el("latency"),
    legend = root.querySelector(".manimux-chunk-legend");
  const legendKey = legend.querySelector("span").lastChild;
  lanes[0].before(el("warmnotice"));
  const preRun = () => phase === "ready" || phase === "warming";
  const starting = () => phase === "draining" || phase === "resetting";
  const layoutNow = () => (phase === "setup" ? el("layout").value : current?.layout || "near");
  function motionPhase(ms) {
    const u = clip(ms, 0, speed);
    if ((current?.method || mode()) === "async") return u / speed;
    return (500 * Math.floor(u / 550) + max(0, (u % 550) - 50)) / 5450;
  }
  const pct = () => motionPhase(elapsed);
  const html = (id, s) => {
    el(id).innerHTML = s;
  };
  const txt = (id, s) => {
    el(id).textContent = s;
  };
  const show = (id, on) => {
    el(id).hidden = !on;
  };
  const on = (id, fn) => el(id).addEventListener("click", fn);
  const setOpen = (section, open) => {
    const elem = el(section);
    elem.querySelector(".legend").setAttribute("aria-expanded", String(open));
    elem.querySelector(".group-body").hidden = !open;
  };
  const counted = (r) => r.saved && r.result !== null && !r.invalid;
  const key = (r) => [r.method, r.layout, r.repeat].join("/");
  const occupied = () => new Set(records.filter(counted).map(key));
  function openRepeats(method, layout) {
    const occupiedNow = occupied();
    return [1, 2].filter((repeat) => !occupiedNow.has(key({ method, layout, repeat })));
  }
  const firstRepeat = () => openRepeats(mode(), el("layout").value)[0];
  function selectedLabel(r) {
    return r.invalid ? "Invalid" : r.result === 1 ? "Completed" : r.result === 0 ? "Not completed" : "Unscored";
  }
  function updatePlan() {
    const n = occupied().size;
    txt("remaining", n === 8 ? "Study complete" : 8 - n + (n === 7 ? " trial left" : " trials left"));
    txt("count", n + "/8 scored");
    el("meter").style.width = 12.5 * n + "%";
    const repeat = firstRepeat();
    txt("repeat", "Layout " + el("layout").value + " · " + (repeat ? "Repeat " + repeat + "/2" : "Complete"));
    const description = "Synthetic - " + name(mode());
    txt("config", description + " · direct");
    txt("policy", description);
    txt("inference", mode() === "serial" ? "Serial · full horizon" : "Async · progress trigger");
    actionTitle.textContent = mode().toUpperCase();
    html(
      "plans",
      methods
        .map((m) => {
          const pending = layouts.map((l) => openRepeats(m, l));
          const left = pending[0].length + pending[1].length;
          const tags = pending
            .map((rs, i) =>
              rs.length
                ? '<span class="tag">' + layouts[i] + " · " + rs.map((r) => "r" + r).join(" ") + "</span>"
                : "",
            )
            .join("");
          return (
            '<div class="method-row ' +
            (m === mode() ? "selected" : "") +
            '"><div class="method-head"><b>Synthetic</b><span class="method-name">' +
            name(m) +
            '</span><span class="method-tally">' +
            (4 - left) +
            '/4</span><b class="due ' +
            (left ? "" : "done") +
            '">' +
            (left ? left + " left" : "Done") +
            '</b></div><div class="meter"><i class="' +
            (left ? "" : "full") +
            '" style="width:' +
            25 * (4 - left) +
            '%"></i></div>' +
            tags +
            "</div>"
          );
        })
        .join(""),
    );
    el("prepare").disabled = !repeat;
    el("start").disabled = !((phase === "warming" && (!study || !!repeat)) || phase === "paused");
    el("warmup").disabled = phase !== "ready";
  }
  function rebuildRecords() {
    const shown = records
        .filter((r) => r.method === mode())
        .slice()
        .reverse(),
      pick = el("record");
    const n = shown.filter(counted).length,
      skipped = shown.filter((r) => !r.saved).length,
      bad = shown.filter((r) => r.invalid && r.saved).length;
    const captions = [];
    if (n) captions.push(n + " scored experiment" + (n === 1 ? "" : "s"));
    if (skipped) captions.push(skipped + " unscored");
    if (bad) captions.push(bad + " invalid");
    txt(
      "recordtext",
      captions.length ? captions.join(" · ") : "No recordings for this Task / Method / Initial pose.",
    );
    selected = shown.includes(selected) ? selected : shown[0];
    pick.replaceChildren(
      ...shown.map(
        (r) =>
          new Option(
            r.layout + " · Repeat " + r.repeat + " · " + selectedLabel(r) + " · #" + r.id,
            String(r.id),
            false,
            r === selected,
          ),
      ),
    );
    show("recordrow", !!selected);
    show("rescore", !!selected);
    show("replay", !!selected);
    el("rescore").disabled = phase !== "setup";
    el("replay").disabled = phase !== "setup";
    el("refresh").disabled = phase === "replay";
  }
  function setup(options = {}) {
    stopAnimation();
    cancelWarmup();
    warmCount = 0;
    phase = "setup";
    notice = options.notice || "";
    score = null;
    elapsed = 0;
    studio.trailFrom = 0;
    if (options.next && !firstRepeat()) {
      const l = layouts.find((v) => openRepeats(mode(), v).length);
      if (l) el("layout").value = l;
    }
    current = null;
    setOpen("setup", true);
    refresh();
  }
  function prepare(useStudy) {
    if (phase !== "setup" || (useStudy && !firstRepeat())) return;
    panel.scrollTop = 0;
    study = useStudy;
    phase = "ready";
    notice = "";
    explaining = false;
    pausedOnce = false;
    elapsed = 0;
    studio.trailFrom = 0;
    current = {
      method: mode(),
      layout: study ? el("layout").value : "near",
      result: null,
      repeat: study ? firstRepeat() : null,
      invalid: false,
      saved: false,
    };
    setOpen("controls", true);
    setOpen("setup", true);
    refresh();
  }
  function cancelWarmup() {
    clearTimeout(warmTimer);
    warmTimer = 0;
  }
  function dockTrace() {
    if (phase !== "warming") return;
    const anchor = streams.offsetWidth ? legend : guide ? el("keep") : el("start");
    if (latency.nextElementSibling !== anchor) anchor.before(latency);
  }
  function plotTrace() {
    if (phase !== "warming") return;
    dockTrace();
    const samples = requests.slice(0, warmCount);
    const n = samples.length;
    const wait = !n;
    txt(
      "samples",
      wait ? "Warmup E2E · waiting for samples" : "Warmup E2E · " + n + " request" + (n === 1 ? "" : "s"),
    );
    txt("lastms", wait ? "" : samples[n - 1].toFixed(1) + " ms");
    spark.toggleAttribute("hidden", wait);
    if (wait) return;
    const width = max(
      148,
      Math.round(latency.clientWidth - (latency.parentElement.classList.contains("group-body") ? 20 : 0)),
    );
    const low = Math.floor(min(...samples)),
      high = Math.ceil(max(...samples));
    const x = (i) => 33 + ((width - 45) * i) / (requests.length - 1);
    const y = (v) => (high === low ? 29 : 9 + (40 * (high - v)) / (high - low));
    const points = samples.map((v, i) => x(i) + "," + y(v)).join(" ");
    spark.setAttribute("viewBox", "0 0 " + width + " 78");
    spark.setAttribute(
      "aria-label",
      "Simulated warmup end-to-end latencies in milliseconds, in order. " +
        samples.join(", ") +
        ". First call excluded from calibration.",
    );
    const lines = high === low ? [high] : [high, low];
    spark.innerHTML =
      lines
        .map(
          (v) =>
            '<path class="grid" d="M32 ' +
            y(v) +
            " H" +
            (width - 8) +
            '"/><text x="0" y="' +
            (y(v) + 3) +
            '">' +
            v +
            "</text>",
        )
        .join("") +
      '<polyline class="line" points="' +
      points +
      '"/>' +
      samples
        .map(
          (v, i) =>
            '<circle class="' +
            (i ? "" : "first-point") +
            '" cx="' +
            x(i) +
            '" cy="' +
            y(v) +
            '" r="' +
            (i ? "2.6" : "3.4") +
            '"/>',
        )
        .join("") +
      '<text x="33" y="70" text-anchor="middle">1st</text><text x="' +
      (width - 6) +
      '" y="70" text-anchor="end">Request 10</text>';
  }
  function displayWarmChunks() {
    const serial = mode() === "serial";
    for (let i = 0; i < 2; i++) {
      const lane = lanes[i],
        reverse = i === 1 ? " reverse" : "";
      const idx = warmCount - 1 - ((warmCount - 1 + i + 2) % 2);
      if (warmCount === 0 && i === 0) {
        lane.className = "manimux-chunk-lane pending";
        lane.innerHTML =
          '<div class="manimux-chunk-lane-head"><strong>A · #-1</strong><span>sampling</span></div><div class="manimux-chunk-track"><div class="manimux-chunk-cells">' +
          '<b class="manimux-chunk-cell pending"></b>'.repeat(10) +
          "</div></div>";
        continue;
      }
      if (idx < 0) {
        lane.className = "manimux-chunk-lane empty" + reverse;
        lane.innerHTML = emptyLanes[i];
        continue;
      }
      const active = idx === warmCount - 1,
        ms = requests[idx],
        steps = serial ? 10 : 6;
      const pos = active ? min(steps - 1, 1 + (idx % steps)) : steps;
      const shift = !serial && idx > 0 ? 1 : 0;
      const cells = Array.from({ length: 10 }, (_, k) => {
        const j = k - shift;
        const kind =
          j < 0
            ? "latency-trimmed"
            : j >= steps
              ? "future"
              : j < pos
                ? "executed"
                : j === pos
                  ? "current"
                  : "future";
        return '<b class="manimux-chunk-cell ' + kind + '"></b>';
      }).join("");
      const strip = Array.from(
        { length: 10 },
        (_, j) => '<i class="manimux-gripper-step ' + (idx >= 4 && idx < 7 && j > 1 ? "closed" : "") + '"></i>',
      ).join("");
      lane.className = "manimux-chunk-lane " + (active ? "active" : "") + reverse;
      lane.innerHTML =
        '<div class="manimux-chunk-lane-head"><strong>' +
        (i ? "B" : "A") +
        " · #-" +
        (idx + 1) +
        "</strong><span>E2E " +
        ms +
        ' ms</span></div><div class="manimux-chunk-track"><div class="manimux-gripper-strip upper">' +
        strip +
        '</div><div class="manimux-chunk-cells">' +
        cells +
        '</div><div class="manimux-gripper-strip lower">' +
        strip +
        '</div></div><div class="sample-note">Model call ' +
        max(50, Math.round(0.76 * ms)) +
        " ms · Decode / IK 2 ms</div>";
    }
  }
  // These request timings are illustrative. No policy or robot is contacted.
  function activate() {
    if (phase !== "ready") return;
    cancelWarmup();
    warmCount = 0;
    phase = "warming";
    // Illustrative cold and reused-worker requests. The trace does not trigger Start.
    requests = backendWarm
      ? [96, 83, 78, 75, 71, 73, 72, 70, 72, 71]
      : [820, 273, 132, 98, 81, 75, 72, 71, 73, 72];
    warmClock = performance.now();
    refresh();
    function sample() {
      if (phase !== "warming") return;
      warmCount++;
      backendWarm = true;
      displayWarmChunks();
      help();
      plotTrace();
      if (warmCount < requests.length)
        warmTimer = setTimeout(sample, (mode() === "serial" ? 500 : 295) + requests[warmCount]);
    }
    warmTimer = setTimeout(sample, requests[0]);
  }
  function armRollout() {
    if (phase !== "resetting" && phase !== "paused") return;
    phase = "running";
    duration = speed;
    refresh();
    play();
  }
  function start() {
    if (el("start").disabled) return;
    if (phase === "paused") {
      armRollout();
      return;
    }
    if (phase !== "warming") return;
    cancelWarmup();
    current.id = ++sequence;
    if (study) {
      current.layout = el("layout").value;
      current.repeat = firstRepeat();
    }
    phase = "draining";
    refresh();
    const wait = warmCount === 0 ? max(325, requests[0] - (performance.now() - warmClock)) : 325;
    warmTimer = setTimeout(() => {
      if (phase !== "draining") return;
      backendWarm = true;
      warmCount = max(1, warmCount);
      phase = "resetting";
      refresh();
      warmTimer = setTimeout(armRollout, 385);
    }, wait);
  }
  function hold() {
    if (phase !== "running") return;
    stopAnimation();
    phase = "paused";
    pausedOnce = true;
    refresh();
  }
  function finish() {
    if (phase === "replay") {
      setup({ notice: "replayed" });
      return;
    }
    if (preRun() || starting()) {
      setup();
      return;
    }
    if (phase !== "running" && phase !== "paused") return;
    stopAnimation();
    current.duration = elapsed;
    if (!study) {
      setup({ notice: "demo" });
      return;
    }
    records.push(current);
    selected = current;
    evaluate(current);
  }
  function evaluate(r) {
    if (!r) return;
    current = r;
    study = true;
    elapsed = r.duration;
    phase = "evaluation";
    explaining = false;
    score = r.result;
    el("invalid").checked = r.invalid;
    el("seconds").value = r.seconds || "";
    el("note").value = r.note || "";
    el("reviewer").value = r.reviewer || "";
    causeInputs.forEach((x, i) => (x.checked = !!r.causes?.[i]));
    setOpen("evaluation", true);
    setOpen("failure", false);
    txt("skip-score", "Skip evaluation");
    txt(
      "evalstatus",
      r.saved
        ? "Editing saved evaluation. Save creates a revision. Skip keeps the previous label."
        : "🟡 Save a task result, or click Skip evaluation.",
    );
    updateScore();
    refresh();
  }
  function updateScore() {
    const invalid = el("invalid").checked;
    for (const [n, k] of ["zero", "one"].entries()) el(k).setAttribute("aria-pressed", String(n === score));
    html(
      "selection",
      invalid
        ? "<b>Invalid trial</b> · excluded from results"
        : score === null
          ? "Select a result."
          : "<b>Score " + score + "</b> · " + (score === 1 ? "Completed" : "Not completed"),
    );
  }
  // Updating a label must never consume a second repeat.
  function save() {
    if (phase !== "evaluation") return;
    const invalid = el("invalid").checked;
    if (score === null && !invalid) {
      txt("selection", "Select a task result before saving.");
      help();
      return;
    }
    if (!el("seconds").reportValidity()) return;
    if (!invalid && records.some((r) => r !== current && counted(r) && key(r) === key(current))) {
      txt("selection", "This repeat already has a score. Edit that record first.");
      return;
    }
    previousTally = occupied().size;
    const revised = current.saved;
    oldLabel = revised ? selectedLabel(current) : "";
    const version = {
      result: score,
      invalid,
      note: el("note").value,
      seconds: score === 1 && !invalid ? el("seconds").value : "",
      reviewer: el("reviewer").value,
      causes: causeInputs.map((x) => x.checked),
    };
    if (!current.history) current.history = [];
    current.history.push(version);
    Object.assign(current, version, { saved: true });
    lastSaved = current;
    selected = current;
    el("method").value = current.method;
    el("layout").value = current.layout;
    const teachEdit = !invalid && !editTaught;
    if (teachEdit) editTaught = true;
    setup({ notice: invalid ? "invalid" : teachEdit ? "firstScore" : revised ? "revised" : "saved", next: true });
  }
  function skipScore() {
    if (phase !== "evaluation") return;
    selected = current;
    setOpen("records", true);
    setup({ notice: current.saved ? "cancelled" : "skipped" });
  }
  function replay() {
    if (phase !== "setup" || !selected) return;
    current = selected;
    phase = "replay";
    elapsed = 0;
    duration = current.duration;
    studio.trailFrom = 0;
    explaining = false;
    setOpen("controls", true);
    refresh();
    play();
  }
  function refresh() {
    const ready = preRun(),
      running = phase === "running",
      paused = phase === "paused",
      idle = phase === "setup",
      scoring = phase === "evaluation",
      replaying = phase === "replay";
    const labels = {
      setup: "🟡 Runtime service ready · ready for next Prepare",
      ready: study ? "🟡 Prepared · adjust layout, then Activate Warmup" : "🟡 Prepared · Activate Warmup",
      warming: "🟡 Warmup running · Start when ready",
      draining: "🟠 Starting rollout · waiting for warmup inference to finish",
      resetting: "🟠 Starting rollout · waiting for backend reset",
      running: "🟢 Runtime confirmed · RUNNING",
      paused: "🟡 Runtime confirmed · PAUSED",
      evaluation: current?.saved
        ? "🟡 Reviewing saved evaluation · save or skip changes"
        : "⚪ Rollout finished · save or skip evaluation",
      replay: "🔵 Replay · recorded experiment",
    };
    if (idle && (main.dataset.mode !== "setup" || !lastChoice)) {
      setOpen("controls", root.clientWidth >= 640 && window.innerHeight >= 915);
    }
    main.dataset.mode = phase;
    txt("status", labels[phase]);
    const warmLabel = {
      ready: "Warmup inactive · click Activate Warmup",
      warming: "Warmup running · Start when ready",
      draining: "Starting · finishing in-flight warmup",
      resetting: "Starting · waiting for backend reset",
    };
    show("warmup", ready || starting() || running || paused);
    show("warmstate", !el("warmup").hidden);
    txt(
      "warmstate",
      warmLabel[phase] || (warmCount > 1 ? "Warmup complete" : "Warmup ended · no latency calibration samples"),
    );
    show("warmnotice", phase === "warming");
    show("latency", phase === "warming");
    legendKey.textContent = phase === "warming" ? "previewed" : "executed";
    show("back", ready);
    show("setup", idle || ready);
    show("choice", idle);
    show("description", idle);
    show("ready", ready);
    if (ready)
      html(
        "ready",
        study
          ? "🟢 <b>Study rollout ready</b> · adjust layout before Start. Save or skip evaluation after Finish."
          : "🔵 <b>Free rollout ready</b> · Finish returns to setup without scoring.",
      );
    for (const k of ["layoutrow", "repeat", "plan"]) show(k, idle || (ready && study));
    el("method").disabled = el("task").disabled = !idle;
    show("overlays", ready || running || paused || replaying);
    show("evaluation", scoring);
    show("receipt", !!(lastSaved && (idle || ready)));
    el("edit").disabled = !idle;
    if (lastSaved)
      html(
        "receiptline",
        (lastSaved.invalid ? "⚪ " : "🟢 ") +
          "<b>Evaluation saved</b> · " +
          lastSaved.layout +
          " · repeat " +
          lastSaved.repeat +
          " · " +
          selectedLabel(lastSaved) +
          (lastSaved.invalid ? "" : " · " + lastSaved.result),
      );
    txt("start", paused || running ? "Resume rollout" : "Start rollout");
    txt(
      "finish",
      !sequence && idle && !lastChoice ? "Finish & Home" : replaying ? "Stop replay" : "Finish rollout",
    );
    el("pause").disabled = !running;
    el("finish").disabled = idle || scoring;
    txt(
      "episode",
      current?.id
        ? "rollout-" +
            String(current.id).padStart(3, "0") +
            " · " +
            (current.repeat ? current.layout + " · r" + current.repeat : "Free run")
        : "—",
    );
    updatePlan();
    rebuildRecords();
    chunks(true);
    help();
    plotTrace();
    requestScene();
  }
  let lastLane = "";
  function chunks(force = false) {
    if (phase === "warming") {
      displayWarmChunks();
      return;
    }
    const live = ["running", "paused", "replay"].includes(phase);
    const serial = mode() === "serial",
      ms = min(5999.999, elapsed),
      span = serial ? 550 : 300;
    const idx = Math.floor(ms / span),
      rem = ms % span,
      block = serial ? 10 : 6,
      wait = serial && rem < 50;
    const pos = clip(Math.floor((rem - (serial ? 50 : 0)) / 50), 0, block - 1);
    cursor = idx * block + pos;
    txt("time", (elapsed / 1000).toFixed(2) + " s");
    txt("step", live || phase === "evaluation" ? String(cursor) : "0");
    const sig = [live, idx, pos, wait, rem >= 200, serial, elapsed === speed].join("-");
    if (lastLane === sig && !force) return;
    lastLane = sig;
    lanes.forEach((lane, i) => {
      let id = idx,
        pending = wait;
      if (idx % 2 !== i) {
        if (!serial && rem >= 200) {
          id = idx + 1;
          pending = true;
        } else {
          id = idx - 1;
          pending = false;
        }
      }
      const reverse = i === 1 ? " reverse" : "";
      if (!live || id < 0) {
        lane.className = "manimux-chunk-lane empty" + reverse;
        lane.innerHTML = emptyLanes[i];
        return;
      }
      const active = id === idx;
      lane.className = "manimux-chunk-lane " + (pending ? "pending" : "active") + reverse;
      const trimmed = !serial && id > 0 ? 1 : 0;
      const cells = Array.from({ length: 10 }, (_, j) => {
        const k = j - trimmed;
        const s = pending
          ? "pending"
          : k < 0
            ? "latency-trimmed"
            : k >= block
              ? "future"
              : !active || k < pos || elapsed === speed
                ? "executed"
                : k === pos
                  ? "current"
                  : "future";
        return '<b class="manimux-chunk-cell ' + s + '"></b>';
      }).join("");
      const strip = (side) =>
        Array.from({ length: 10 }, (_, j) => {
          const t = motionPhase(id * span + (serial ? 50 : 0) + 50 * (j - trimmed));
          return (
            '<i class="manimux-gripper-step ' + (!pending && aperture(side, t) > 0.5 ? "closed" : "") + '"></i>'
          );
        }).join("");
      lane.innerHTML =
        '<div class="manimux-chunk-lane-head"><strong>' +
        (i ? "B" : "A") +
        " · #" +
        (id + 1) +
        "</strong><span>" +
        (pending ? "sampling" : "E2E 50 ms") +
        '</span></div><div class="manimux-chunk-track"><div class="manimux-gripper-strip upper">' +
        strip(-1) +
        '</div><div class="manimux-chunk-cells">' +
        cells +
        '</div><div class="manimux-gripper-strip lower">' +
        strip(1) +
        "</div></div>" +
        (pending ? "" : '<div class="sample-note">Model call 50 ms</div>');
    });
  }
  function stopAnimation() {
    cancelAnimationFrame(frame);
    frame = 0;
  }
  const reached = () => travel(1, pct()) >= 0.4;
  function play() {
    stopAnimation();
    tick = 0;
    started = performance.now() - elapsed;
    const step = (now) => {
      if (phase !== "running" && phase !== "replay") return;
      if (now - tick >= 33 || !tick) {
        tick = now;
        elapsed = el("motion").checked ? min(duration, max(elapsed, now - started)) : duration;
        chunks();
        draw(pct());
        if (
          guide &&
          ((focus === "pause" && elapsed > 2450) || (focus === "finish" && reached() && lastChoice !== "hit"))
        )
          help();
      }
      if (elapsed >= duration) {
        if (phase === "replay") setup({ notice: "replayed" });
        else help();
        return;
      }
      frame = requestAnimationFrame(step);
    };
    frame = requestAnimationFrame(step);
  }
  // The guide follows application state, including shortcuts and optional detours.
  let activeTarget = null;
  function putHelp(target, badge, step, total, title, copy, more = "", tag = "") {
    const cardKey = tag || target;
    if (lastChoice !== cardKey) {
      coach.classList.remove("enter");
      void coach.offsetWidth;
      coach.classList.add("enter");
    }
    lastChoice = cardKey;
    focus = target;
    txt("badge", badge);
    txt("progress", tag === "overview" || target === "choice" ? "" : step + " / " + total);
    txt("title", title);
    html("copy", copy);
    show("more", !!more);
    html("more", more);
    txt("foot", phase === "warming" ? "Simulated timing" : "Simulation only");
    html(
      "steps",
      Array.from(
        { length: target === "choice" ? 0 : total },
        (_, i) => '<i class="' + (i + 1 === step ? "current" : i < step ? "done" : "") + '"></i>',
      ).join(""),
    );
    positionHelp();
    // Keep both the hint and its highlighted control in view as the layout changes.
    const anchor = activeTarget;
    if (!anchor) return;
    if (root.clientWidth >= 640) {
      const p = panel.getBoundingClientRect(),
        a = anchor.getBoundingClientRect();
      if (a.top < p.top + 55) panel.scrollTop -= p.top + 55 - a.top;
      else if (a.bottom > p.bottom - 22) panel.scrollTop += a.bottom - p.bottom + 22;
      positionHelp();
    } else if (phase === "running" || phase === "paused" || phase === "ready") {
      // Prefer a full view of the moving arms whenever both fit.
      const bottom = anchor.getBoundingClientRect().bottom + window.scrollY;
      window.scrollTo(0, Math.max(0, bottom - innerHeight + 18));
    } else if (phase !== "setup" || notice) {
      const a = anchor.getBoundingClientRect(),
        c = coach.getBoundingClientRect();
      if (a.bottom > innerHeight - 16 || c.top < 0)
        window.scrollBy(0, c.top - Math.max(12, (innerHeight - a.bottom + c.top) / 2));
    }
  }
  function help() {
    show("coach", guide);
    show("reopen", !guide);
    el("guideon").checked = guide;
    if (!guide) {
      show("tip", false);
      activeTarget?.classList.remove("target");
      activeTarget = null;
      main.append(coach);
      return;
    }
    const num = occupied().size,
      ratio = num + "/8",
      route = study ? "EXPERIMENT" : "DEMO",
      n = study ? 8 : 5,
      run = current;
    const about = phase === "setup" && (!notice || notice === "demo") && !!firstRepeat();
    show("keep", phase === "setup" && notice === "firstScore");
    show("framework", about);
    el("framework").setAttribute("aria-pressed", String(explaining));
    txt("framework", explaining ? "Back to the two modes" : "How this setup works");
    if (about && explaining) {
      const timing =
        mode() === "serial"
          ? "Serial executes all 10 steps before asking for another chunk."
          : "Async requests the next chunk while this one is moving.";
      return putHelp(
        "choice",
        "MANIMUX",
        1,
        1,
        "One task, two methods",
        "The policy predicts 10 actions. <b>" + timing + "</b> The direct executor sends the actions to YAM.",
        "2 methods × 2 layouts × 2 repeats give <b>8 study trials</b>. Demos use the same method without taking a repeat.",
        "overview",
      );
    }
    if (phase === "setup") {
      if (notice === "firstScore")
        return putHelp(
          "edit",
          "EXPERIMENT",
          7,
          8,
          "First score saved · " + ratio,
          "Click <b>Edit last evaluation</b> to reopen " +
            lastSaved.layout +
            " · repeat " +
            lastSaved.repeat +
            " and review your result.",
          "A correction updates the same trial.",
        );
      if (notice === "cancelled")
        return putHelp(
          "plan",
          "EXPERIMENT",
          8,
          8,
          "Previous score kept",
          "Your changes were discarded. Study progress is still <b>" + ratio + "</b>.",
        );
      if (notice === "revised")
        return putHelp(
          "plan",
          "EXPERIMENT",
          8,
          8,
          "Revision saved · " + ratio,
          oldLabel !== selectedLabel(lastSaved)
            ? "<b>" +
                oldLabel +
                " → " +
                selectedLabel(lastSaved) +
                "</b> for " +
                lastSaved.layout +
                " · repeat " +
                lastSaved.repeat +
                "."
            : "Your update belongs to the original trial.",
          previousTally === num ? "The same repeat still counts once." : "This repeat now has a valid score.",
        );
      if (notice === "demo" && firstRepeat())
        return putHelp(
          "prepare",
          "DEMO",
          5,
          5,
          "Demo finished · " + ratio + " scored",
          "No score was requested. Choose <b>Prepare Experiment</b> to log a trial for the selected layout.",
        );
      if (notice === "skipped")
        return putHelp(
          "rescore",
          "EXPERIMENT",
          6,
          8,
          "Unscored · " + ratio + " scored",
          "This repeat is still open. Click <b>Score selected experiment</b> to rate the saved episode.",
        );
      if (notice === "invalid")
        return putHelp(
          "plan",
          "EXPERIMENT",
          8,
          8,
          "Invalid trial · " + ratio + " scored",
          "This result is excluded. The same repeat is available again.",
        );
      if (notice === "saved")
        return putHelp(
          "plan",
          "EXPERIMENT",
          8,
          8,
          previousTally === num ? "Updated · " + ratio + " scored" : previousTally + "/8 → " + ratio + " scored",
          lastSaved.result === 0
            ? "<b>Not completed</b> counts as a valid attempt. Skipped and invalid trials stay out of the count."
            : "<b>" +
                name(lastSaved.method) +
                " · " +
                lastSaved.layout +
                " · repeat " +
                lastSaved.repeat +
                "</b> now has a score.",
          num === 8 ? "All eight trials have a score." : "See the remaining repeats below each method.",
        );
      if (notice === "replayed")
        return putHelp(
          "records",
          "REPLAY",
          1,
          1,
          "Replay finished",
          "The recording was replayed locally. Study progress is still <b>" + ratio + "</b>.",
        );
      if (!firstRepeat()) {
        if (num === 8)
          return putHelp(
            "plan",
            "EXPERIMENT",
            8,
            8,
            "All trials scored",
            "You can still choose <b>Prepare Run</b> for a free rollout.",
          );
        return putHelp(
          "layoutrow",
          "EXPERIMENT",
          1,
          8,
          "Layout complete",
          "Choose a layout or method with repeats left, or start a free run.",
        );
      }
      return putHelp(
        "choice",
        "FIRST ROLLOUT",
        1,
        5,
        "Choose how to run",
        '<b class="demo">Prepare Run</b> for an unscored demo.',
        '<b class="study">Prepare Experiment</b> to score a trial and review the saved result.',
      );
    }
    if (preRun() && study && !firstRepeat())
      return putHelp(
        "layoutrow",
        route,
        2,
        n,
        "Choose another layout",
        "This layout already has two scored repeats. Pick the other layout before starting.",
      );
    if (phase === "ready") {
      const identity = study ? "Check <b>" + layoutNow() + " · repeat " + firstRepeat() + "/2</b>. " : "";
      return putHelp(
        "warmup",
        route,
        2,
        n,
        "Warm up the policy",
        identity + "Click <b>Activate Warmup</b> to preview predictions while the arms hold position.",
        "The first call may include queueing or model initialization.",
      );
    }
    if (phase === "warming") {
      if (!warmCount)
        return putHelp(
          "warmstate",
          route,
          3,
          n,
          "Waiting for the first call",
          "Watch end-to-end latency. It includes more than the model call. The arms stay still.",
        );
      const tail = requests.slice(max(1, warmCount - 3), warmCount).join(" · ");
      const trend =
        '<span class="lat-note">First ' +
        requests[0] +
        " ms" +
        (tail ? "<br>Recent " + tail + " ms" : "") +
        "</span>";
      if (warmCount < 4)
        return putHelp(
          "warmstate",
          route,
          3,
          n,
          "Watch the next requests",
          "The first request appears in the chart but is excluded from latency calibration.",
          trend,
          "waiting",
        );
      return putHelp(
        "start",
        route,
        3,
        n,
        "Compare recent requests",
        "When the timing looks steady, click <b>Start rollout</b>" +
          (study ? " to lock the layout." : ".") +
          " You decide when to start.",
        trend,
        "review",
      );
    }
    if (starting())
      return putHelp(
        "warmstate",
        route,
        3,
        n,
        "Starting your rollout",
        "ManiMux finishes pending requests, clears the preview and waits for the backend reset.",
        "The rollout uses a fresh prediction.",
        "handoff",
      );
    if (phase === "paused")
      return putHelp(
        "start",
        route,
        4,
        n,
        "Resume the same rollout",
        "Click <b>Resume rollout</b>. The arms and action cursor continue from the point where you paused.",
      );
    if (phase === "running") {
      if (!pausedOnce && elapsed <= 2450)
        return putHelp(
          "pause",
          route,
          4,
          n,
          "Try Pause / Hold",
          "Freeze both arms mid-reach. The action cursor pauses with them.",
        );
      return putHelp(
        "finish",
        route,
        4,
        n,
        reached() ? "Both targets reached" : "Watch the two grippers",
        reached()
          ? "Click <b>Finish rollout</b> " +
              (study ? "to evaluate this attempt." : "to end the demo without a score.")
          : "Wait for the rings to turn green, then click <b>Finish rollout</b>.",
        mode() === "serial" ? "Serial waits between chunks." : "Async requests a new chunk while moving.",
        reached() ? "hit" : "watch",
      );
    }
    if (phase === "replay")
      return putHelp(
        "finish",
        "REPLAY",
        1,
        1,
        "Replaying " + run.layout + " · r" + run.repeat,
        "Watching a saved trial does not change its result.",
      );
    if (phase === "evaluation") {
      if (el("invalid").checked)
        return putHelp(
          "save",
          route,
          run.saved ? 7 : 6,
          n,
          "Exclude this trial",
          "Click <b>Save evaluation</b> to mark it invalid. This repeat will be open.",
        );
      if (run.saved && score !== null) {
        if (score !== run.result || run.invalid)
          return putHelp(
            "save",
            route,
            7,
            n,
            "Save your correction",
            "<b>" +
              selectedLabel(run) +
              " → " +
              (score ? "Completed" : "Not completed") +
              "</b> for " +
              run.layout +
              " · repeat " +
              run.repeat +
              ".",
            "Save a revision or click <b>Skip evaluation</b> to keep the original.",
          );
        return putHelp(
          "results",
          route,
          7,
          n,
          "Review your saved result",
          "<b>" +
            name(run.method) +
            " · " +
            run.layout +
            " · repeat " +
            run.repeat +
            "</b>. Change the label if needed, or add a note.",
          "<b>Save evaluation</b> creates a revision. <b>Skip evaluation</b> keeps the original.",
        );
      }
      if (score === null)
        return putHelp(
          "results",
          route,
          5,
          n,
          "Did both tips reach the rings?",
          reached()
            ? "Both targets turned green. Choose the result you observed."
            : "The rollout ended before both rings turned green. Choose the result you observed.",
          "<b>Skip evaluation</b> leaves the trial unscored.",
        );
      return putHelp(
        "save",
        route,
        6,
        n,
        score ? "Save the success" : "Save the failed attempt",
        "Click <b>Save evaluation</b>. A valid attempt counts toward progress even when the task fails.",
      );
    }
  }
  function positionHelp() {
    dockTrace();
    if (!guide || !focus) return;
    const target = el(focus);
    let anchor = target;
    const body = target.closest(".group-body");
    if (body?.hidden) anchor = body.parentElement;
    if (activeTarget !== anchor) {
      activeTarget?.classList.remove("target");
      activeTarget = anchor;
      anchor.classList.add("target");
    }
    if (root.clientWidth < 640) {
      tip.hidden = true;
      if (coach.nextElementSibling !== anchor) anchor.before(coach);
      return;
    }
    if (coach.parentElement !== main) main.append(coach);
    const r = main.getBoundingClientRect(),
      t = anchor.getBoundingClientRect();
    const x = t.left - r.left,
      y = t.top - r.top + t.height / 2;
    const left = streams.offsetWidth ? streams.offsetWidth + streams.offsetLeft + 8 : 8;
    const width = clip(x - left - 34, 240, 325);
    coach.style.width = width + "px";
    let top = clip(y - coach.offsetHeight * 0.5, 12, r.height - coach.offsetHeight - 12);
    if (preRun() || starting() || phase === "running" || phase === "paused" || notice === "firstScore")
      top = max(12, min(top - 20, y + 31 - coach.offsetHeight));
    if (phase === "evaluation") top = max(top, y - 25);
    coach.style.left = x - width - 32 + "px";
    coach.style.top = top + "px";
    tip.style.left = x - 33 + "px";
    tip.style.top = clip(y, top + 19, top + coach.offsetHeight - 19) + "px";
    tip.hidden = false;
  }
  function setGuide(enabled) {
    guide = enabled;
    if (!enabled) explaining = false;
    help();
    plotTrace();
    requestScene();
  }
  function requestScene() {
    if (!root.clientWidth) return;
    scene.resize();
    draw(pct());
  }
  function choose() {
    if (preRun() && current) current.layout = el("layout").value;
    notice = "";
    updatePlan();
    rebuildRecords();
    help();
    requestScene();
  }
  el("method").onchange = el("layout").onchange = choose;
  el("record").onchange = () => {
    selected = records.find((r) => r.id === Number(el("record").value));
    notice = "";
    help();
  };
  on("free", () => prepare(false));
  on("prepare", () => prepare(true));
  on("back", () => setup());
  on("warmup", activate);
  on("start", start);
  on("pause", hold);
  on("finish", finish);
  on("keep", () => {
    notice = "saved";
    help();
    requestScene();
  });
  on("hide", () => setGuide(false));
  on("reopen", () => setGuide(true));
  on("framework", () => {
    explaining = !explaining;
    help();
  });
  on("zero", () => {
    score = 0;
    updateScore();
    help();
  });
  on("one", () => {
    score = 1;
    updateScore();
    help();
  });
  el("invalid").onchange = () => {
    updateScore();
    help();
  };
  on("save", save);
  on("skip-score", skipScore);
  on("edit", () => evaluate(lastSaved));
  on("rescore", () => evaluate(selected));
  on("replay", replay);
  on("refresh", () => {
    rebuildRecords();
    txt("refresh", "Records refreshed");
    setTimeout(() => txt("refresh", "Refresh records"), 1000);
  });
  root.querySelectorAll(".legend").forEach((btn) =>
    btn.addEventListener("click", () => {
      const group = btn.parentElement;
      setOpen(group.id.substring(3), btn.getAttribute("aria-expanded") === "false");
      positionHelp();
      requestScene();
    }),
  );
  el("guideon").onchange = (e) => setGuide(e.target.checked);
  el("keys").onchange = (e) => main.classList.toggle("no-keys", !e.target.checked);
  function settings(open) {
    show("menu", open);
    el("settings").setAttribute("aria-expanded", String(open));
  }
  on("settings", () => settings(el("menu").hidden));
  on("reset", () => {
    studio.azimuth = 1;
    studio.pitch = 0.46;
    settings(false);
    requestScene();
  });
  el("motion").checked = !reduced.matches;
  for (const id of ["grid", "pred", "trail", "frames"]) el(id).onchange = requestScene;
  on("clear", () => {
    studio.trailFrom = pct();
    requestScene();
  });
  root.addEventListener("pointerdown", (e) => {
    if (!e.target.closest("#mg-menu,#mg-settings")) settings(false);
  });
  canvas.addEventListener("pointerdown", (e) => {
    drag = [e.clientX, e.clientY, studio.azimuth, studio.pitch];
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!drag) return;
    studio.azimuth = drag[2] + (e.clientX - drag[0]) * 0.009;
    studio.pitch = clip(drag[3] + (e.clientY - drag[1]) * 0.006, 0.12, 1.43);
    requestScene();
  });
  canvas.addEventListener("lostpointercapture", () => {
    drag = null;
  });
  document.addEventListener("keydown", (e) => {
    if (e.defaultPrevented || e.repeat || e.altKey || e.ctrlKey || e.metaKey) return;
    if (e.key === "Escape") {
      if (!el("menu").hidden) settings(false);
      else setGuide(false);
      return;
    }
    if (e.target.closest("textarea,select,input,a")) return;
    const k = e.key.toLowerCase();
    if (k === "enter" && e.target.closest("button:enabled") && e.target.matches(":focus-visible")) return;
    if (!el("keys").checked && k !== "enter") return;
    const id = { z: "free", x: "prepare", u: "warmup", enter: "start", f: "finish", p: "pause" }[k];
    if (id && el(id).getClientRects().length && !el(id).disabled) {
      e.preventDefault();
      el(id).click();
    }
  });

  const observer = new ResizeObserver(() => {
    positionHelp();
    plotTrace();
    requestScene();
  });
  [main, canvas, panel, coach].forEach((node) => observer.observe(node));
  panel.addEventListener("scroll", positionHelp, { passive: true });
  document.fonts.ready.then(() => {
    positionHelp();
    requestScene();
  });
  // README links select a simulated mode. Warmup and Start stay manual.
  const entry = new URLSearchParams(location.search).get("mode");
  if (entry === "demo" || entry === "experiment") prepare(entry === "experiment");
  else refresh();
}
boot().catch((error) => {
  console.error(error);
  root.hidden = true;
  loading.hidden = false;
  loading.textContent = "The tutorial could not load. Reload this page or open the RoboGUI guide above.";
});
