"use strict";
// The page for `bog serve`. Every piece of data reaches the DOM as text
// (textContent or a text node), never as markup; the CSP forbids inline
// script and style. View state lives in the URL fragment; the per-launch
// token moves from the fragment to localStorage and goes out as a bearer
// header on every /api call.
(() => {
  const ACTIVE_MS = 5 * 60 * 1000;
  const FEED_EVERY_MS = 3000;
  const LIST_EVERY_MS = 10000;
  const RETRY_EVERY_MS = 10000;
  const COUNTS_EVERY_MS = 2000;
  const FILTER_DELAY_MS = 300;
  const PAGE_SIZE = 50;
  const DAY_MS = 86400000;
  const TOKEN_KEY = `bog-token-${location.port}`;

  const BADGES = { auto: ["a", "Auto"], explicit: ["e", "Explicit"], captured: ["c", "Captured"] };
  const ACTIONS = {
    "session-start": "Session start",
    prompt: "At prompt",
    tools: "After tools",
    search: "Search",
    get: "Get",
    save: "Save",
    transcripts: "Transcripts",
    saved: "Saved",
    extracted: "Extracted",
    summary: "Summary",
  };
  const EVENTS = { "session-start": "session start", prompt: "at prompt", tools: "after tools" };
  const LABELS = { "nothing-delivered": "nothing delivered", "not-active": "bog not active" };

  const $ = (id) => document.getElementById(id);

  function h(tag, attrs, ...kids) {
    const el = document.createElement(tag);
    for (const [name, value] of Object.entries(attrs || {})) {
      if (value === null || value === undefined || value === false) continue;
      if (name === "class") el.className = value;
      else if (name === "text") el.textContent = value;
      else if (name.startsWith("on")) el.addEventListener(name.slice(2), value);
      else el.setAttribute(name, value === true ? "" : String(value));
    }
    for (const kid of kids.flat()) {
      if (kid === null || kid === undefined || kid === false) continue;
      el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
    }
    return el;
  }

  // --- time -------------------------------------------------------------------------

  const pad = (n) => String(n).padStart(2, "0");
  const clock = (d) => `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
  const hm = (d) => `${pad(d.getHours())}:${pad(d.getMinutes())}`;
  const midnight = (d) => new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime();
  const sameDay = (a, b) => midnight(a) === midnight(b);
  const date = (iso) => (iso ? new Date(iso) : null);
  const recent = (iso) => Boolean(iso) && Date.now() - Date.parse(iso) < ACTIVE_MS;
  /**
   * A turn running now, or activity in the last 5 minutes in a session still open; the dot beats the ring.
   * With no instance seen anywhere, whether a session is open is unknown and recent activity alone counts.
   */
  const isLive = (s, seen) => s.running === "busy" || (recent(s.last_active) && (s.running === "idle" || !seen));

  function marker(s, seen) {
    let label = null;
    if (s.running === "busy") label = "Working now";
    else if (isLive(s, seen)) label = "Active in the last 5 minutes";
    else if (s.running === "idle") label = "Open, idle";
    if (!label) return null;
    const ring = label === "Open, idle";
    return h("span", { class: ring ? "dot ring" : "dot", role: "img", title: label, "aria-label": label });
  }

  function dayName(d) {
    const days = Math.round((midnight(new Date()) - midnight(d)) / DAY_MS);
    if (days === 0) return "Today";
    if (days === 1) return "Yesterday";
    const options = { day: "numeric", month: "short" };
    if (d.getFullYear() !== new Date().getFullYear()) options.year = "numeric";
    return d.toLocaleDateString(undefined, options);
  }

  const dayTime = (d) => (d ? `${dayName(d)} ${hm(d)}` : "unknown");
  const lastTime = (last, start) => (start && sameDay(last, start) ? clock(last) : `${dayName(last)} ${clock(last)}`);

  function age(created, at) {
    const days = Math.floor((Date.parse(at) - Date.parse(created)) / DAY_MS);
    return `${Math.max(days, 0)}d`;
  }

  function latency(ms, action) {
    const text = ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`;
    return action === "tools" ? `${text} after prompt` : text;
  }

  const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;
  const short = (session) => session.slice(0, 8);

  // --- the token and the API ----------------------------------------------------------

  function takeToken() {
    const params = new URLSearchParams(location.hash.slice(1));
    const token = params.get("token");
    if (token !== null) {
      localStorage.setItem(TOKEN_KEY, token);
      params.delete("token");
      const rest = params.toString();
      history.replaceState(null, "", location.pathname + location.search + (rest ? `#${rest}` : ""));
    }
    return localStorage.getItem(TOKEN_KEY) || "";
  }

  const token = takeToken();
  let answered = false;
  let disconnected = false;
  let refused = false;

  async function api(path, etag) {
    const headers = { Authorization: `Bearer ${token}` };
    if (etag) headers["If-None-Match"] = etag;
    let response;
    try {
      response = await fetch(path, { headers, cache: "no-store" });
    } catch {
      throw { kind: "network" };
    }
    if (response.status === 304) {
      answered = true;
      reconnected();
      return { fresh: true };
    }
    let body = null;
    try {
      body = await response.json();
    } catch {
      body = null;
    }
    if (response.status === 403 && body && body.error === "token") throw { kind: "token", message: body.message };
    if (!response.ok) {
      const { error: code, message, projects, reason: osReason } = body || {};
      throw { kind: "http", status: response.status, code, message, projects, osReason };
    }
    answered = true;
    reconnected();
    return { data: body, etag: response.headers.get("ETag") };
  }

  const reason = (e) => (e.kind === "network" ? "bog serve is not answering." : e.message || `HTTP ${e.status}`);

  /** True when the failure is the connection's or the token's, which the whole page shows. */
  function handled(e) {
    if (e.kind === "network") {
      if (!disconnected) {
        disconnected = true;
        renderFeed();
        renderLive();
      }
      return true;
    }
    if (e.kind === "token") {
      refused = true;
      stopPolling();
      if (answered) {
        const alert = $("alert");
        alert.textContent = e.message;
        alert.hidden = false;
      } else {
        $("token").hidden = false;
      }
      return true;
    }
    return false;
  }

  function reconnected() {
    if (disconnected) {
      disconnected = false;
      renderFeed();
      renderLive();
    }
  }

  // --- polling ------------------------------------------------------------------------

  const timers = { list: 0, feed: 0 };

  function schedule(name, task, ms) {
    clearTimeout(timers[name]);
    if (!document.hidden && !refused) timers[name] = setTimeout(task, disconnected ? RETRY_EVERY_MS : ms);
  }

  function stopPolling() {
    clearTimeout(timers.list);
    clearTimeout(timers.feed);
  }

  document.addEventListener("visibilitychange", () => {
    if (document.hidden) stopPolling();
    else if (!refused) {
      pollSessions();
      pollFeed();
    }
  });

  // --- the view in the fragment --------------------------------------------------------

  function readView() {
    const p = new URLSearchParams(location.hash.slice(1));
    return {
      session: p.get("session") || null,
      memory: p.get("memory") || null,
      q: p.has("q") ? p.get("q") : null,
      subs: p.get("subs") === "1",
      hl: p.get("hl") || null,
    };
  }

  let view = { session: null, memory: null, q: null, subs: false, hl: null };

  function go(change, replace = false) {
    const next = { ...view, ...change };
    const p = new URLSearchParams();
    if (next.session) p.set("session", next.session);
    if (next.memory) p.set("memory", next.memory);
    if (next.q !== null) p.set("q", next.q);
    if (next.subs) p.set("subs", "1");
    if (next.hl) p.set("hl", next.hl);
    const rest = p.toString();
    const url = location.pathname + location.search + (rest ? `#${rest}` : "");
    if (replace) history.replaceState(null, "", url);
    else history.pushState(null, "", url);
    apply();
  }

  function apply(first = false) {
    const old = view;
    view = readView();
    if (first || view.session !== old.session) openSession(view.session);
    else if (view.hl !== old.hl || view.subs !== old.subs) renderFeed(true);
    if (first || view.memory !== old.memory) openPanel(view.memory);
    if (first || view.q !== old.q) showSearch(view.q);
    markSelected();
    renderLive();
  }

  window.addEventListener("popstate", () => apply());

  // --- the session list -----------------------------------------------------------------

  const list = { rows: [], total: 0, etag: null, q: "", status: "loading", error: "", unreadable: false, filter: "", projects: "", seen: false };
  const rowEls = new Map();
  let filterTimer = 0;

  async function pollSessions() {
    clearTimeout(timers.list);
    const q = list.filter;
    try {
      const same = list.status === "ok" && list.q === q;
      const first = await api(`/api/sessions?q=${encodeURIComponent(q)}&offset=0`, same ? list.etag : null);
      if (q !== list.filter) return;
      if (!first.fresh) {
        let rows = first.data.rows;
        const wanted = Math.max(same ? list.rows.length : 0, PAGE_SIZE);
        for (let offset = rows.length; offset < wanted && offset < first.data.total; offset += PAGE_SIZE) {
          const more = await api(`/api/sessions?q=${encodeURIComponent(q)}&offset=${offset}`);
          rows = rows.concat(more.data.rows);
        }
        if (q !== list.filter) return;
        Object.assign(list, { rows, total: first.data.total, etag: first.etag, q, status: "ok", projects: first.data.projects, seen: first.data.sees_instances });
        renderSessions();
        renderFeedNames();
        if (!feed.session) renderFeed();
      }
    } catch (e) {
      if (!handled(e)) {
        const unreadable = e.code === "projects";
        Object.assign(list, { status: "error", error: unreadable ? `${e.osReason}.` : reason(e), unreadable });
        if (e.projects) list.projects = e.projects;
        renderSessions();
      }
    }
    const counting = list.rows.some((r) => r.counts === null);
    schedule("list", pollSessions, counting ? COUNTS_EVERY_MS : LIST_EVERY_MS);
  }

  async function showOlder() {
    const q = list.filter;
    try {
      const more = await api(`/api/sessions?q=${encodeURIComponent(q)}&offset=${list.rows.length}`);
      if (q !== list.filter) return;
      list.rows = list.rows.concat(more.data.rows);
      list.total = more.data.total;
      renderSessions();
    } catch (e) {
      handled(e);
    }
  }

  $("filter").addEventListener("input", () => {
    clearTimeout(filterTimer);
    list.filter = $("filter").value.trim();
    list.status = "filtering";
    renderSessions();
    filterTimer = setTimeout(pollSessions, FILTER_DELAY_MS);
  });

  function skeleton(n) {
    return Array.from({ length: n }, (_, i) =>
      h("div", { class: "skrow", "aria-hidden": "true" }, h("div", { class: `sk w${i % 5}` }), h("div", { class: "sk wide" }))
    );
  }

  function retryButton(task) {
    return h("button", { class: "retry", type: "button", onclick: task }, "Retry");
  }

  const rowName = (r) => r.repo || r.cwd || `Session ${short(r.session)}`;

  function countsText(r) {
    if (r.label) return LABELS[r.label] || r.label;
    if (!r.counts) return "…";
    const c = r.counts;
    return `${plural(c.recalls, "recall", "recalls")} · ${c.captured} captured · ${plural(c.runs, "subagent", "subagents")}`;
  }

  function fillRow(li, r) {
    const started = date(r.started);
    const last = date(r.last_active);
    const prompt = r.first_prompt || (r.transcript ? "No prompt yet" : "Transcript not found");
    li.replaceChildren(
      h(
        "span",
        { class: "top" },
        marker(r, list.seen),
        h("span", { text: rowName(r) })
      ),
      h("span", { class: r.first_prompt ? "p" : "p none", text: prompt }),
      h("span", { class: "t", text: `${dayTime(started || last)} · last ${lastTime(last, started || last)}` }),
      h("span", { class: "t", text: countsText(r) })
    );
  }

  function renderSessions() {
    const box = $("slist");
    if (list.status === "loading") return box.replaceChildren(...skeleton(3));
    if (list.status === "filtering") return box.replaceChildren(h("div", { class: "msg" }, "Filtering…"));
    if (list.status === "error") {
      return box.replaceChildren(
        h(
          "div",
          { class: "msg" },
          list.unreadable
            ? h("strong", {}, "Could not read ", h("span", { class: "mono", text: list.projects }), ".")
            : h("strong", { text: "Could not read the sessions." }),
          list.error,
          retryButton(retrySessions)
        )
      );
    }
    if (!list.rows.length) {
      rowEls.clear();
      if (list.q) return box.replaceChildren(h("div", { class: "msg" }, "No sessions match ", h("b", { text: list.q }), "."));
      return box.replaceChildren(
        h(
          "div",
          { class: "msg" },
          h("strong", { text: "No sessions found." }),
          "Claude Code transcripts are read from ",
          h("span", { class: "mono", text: list.projects }),
          "."
        )
      );
    }
    let ul = box.querySelector("ul.list");
    if (!ul) {
      ul = h("ul", { class: "list", role: "listbox", "aria-label": "Sessions" });
      ul.addEventListener("click", onRowClick);
      ul.addEventListener("keydown", onListKey);
      box.replaceChildren(ul);
      rowEls.clear();
    }
    const focused = document.activeElement && document.activeElement.closest(".row");
    const focusedId = focused ? focused.dataset.id : null;
    const anchor = scrollAnchor(box, ul);
    const wanted = new Set(list.rows.map((r) => r.session));
    for (const [id, el] of rowEls) {
      if (!wanted.has(id)) {
        el.remove();
        rowEls.delete(id);
      }
    }
    list.rows.forEach((r, i) => {
      let li = rowEls.get(r.session);
      if (!li) {
        li = h("li", { class: "row", role: "option", tabindex: "-1", "data-id": r.session });
        rowEls.set(r.session, li);
      }
      fillRow(li, r);
      if (ul.children[i] !== li) ul.insertBefore(li, ul.children[i] || null);
    });
    if (anchor) {
      const el = rowEls.get(anchor.id);
      if (el) box.scrollTop = el.offsetTop - anchor.delta;
    }
    let older = box.querySelector(".older");
    if (list.rows.length < list.total) {
      if (!older) box.append(h("button", { class: "older", type: "button", onclick: showOlder }, "Show older"));
    } else if (older) older.remove();
    markSelected();
    if (focusedId && rowEls.has(focusedId) && document.activeElement !== rowEls.get(focusedId)) rowEls.get(focusedId).focus();
  }

  function retrySessions() {
    list.status = "loading";
    renderSessions();
    pollSessions();
  }

  /** The first row in view and its distance from the top, so rows added above it do not move it. */
  function scrollAnchor(box, ul) {
    if (box.scrollTop === 0) return null;
    for (const li of ul.children) {
      if (li.offsetTop + li.offsetHeight > box.scrollTop) return { id: li.dataset.id, delta: li.offsetTop - box.scrollTop };
    }
    return null;
  }

  function markSelected() {
    let tabbable = null;
    for (const [id, li] of rowEls) {
      const selected = id === view.session;
      li.setAttribute("aria-selected", String(selected));
      if (selected) tabbable = li;
    }
    const current = $("slist").querySelector('.row[tabindex="0"]');
    if (!tabbable) tabbable = current && current.isConnected ? current : $("slist").querySelector(".row");
    for (const li of rowEls.values()) li.tabIndex = li === tabbable ? 0 : -1;
  }

  function onRowClick(ev) {
    const li = ev.target.closest(".row");
    if (li) go({ session: li.dataset.id, q: null, hl: null });
  }

  function onListKey(ev) {
    const li = ev.target.closest(".row");
    if (!li) return;
    if (ev.key === "Enter" || ev.key === " ") {
      ev.preventDefault();
      go({ session: li.dataset.id, q: null, hl: null });
      return;
    }
    rove(ev, [...li.parentElement.children], li);
  }

  /** Arrow keys, Home and End move the one tab stop among `rows`. */
  function rove(ev, rows, current) {
    const i = rows.indexOf(current);
    const next = { ArrowDown: i + 1, ArrowUp: i - 1, Home: 0, End: rows.length - 1 }[ev.key];
    if (next === undefined) return false;
    ev.preventDefault();
    const target = rows[Math.max(0, Math.min(rows.length - 1, next))];
    for (const row of rows) row.tabIndex = row === target ? 0 : -1;
    target.focus();
    target.scrollIntoView({ block: "nearest" });
    return true;
  }

  // --- the feed ------------------------------------------------------------------------

  const feed = {
    session: null,
    data: null,
    etag: null,
    status: "none",
    error: "",
    seen: new Set(),
    fresh: 0,
    following: true,
    scrollTop: 0,
    expanded: new Set(),
    placed: false,
  };

  function openSession(id) {
    clearTimeout(timers.feed);
    Object.assign(feed, {
      session: id,
      data: null,
      etag: null,
      status: id ? "loading" : "none",
      error: "",
      seen: new Set(),
      fresh: 0,
      following: true,
      scrollTop: 0,
      expanded: new Set(),
      placed: false,
    });
    renderFeed();
    if (id) pollFeed();
  }

  async function pollFeed() {
    clearTimeout(timers.feed);
    const id = feed.session;
    if (!id) return;
    try {
      const reply = await api(`/api/sessions/${encodeURIComponent(id)}`, feed.etag);
      if (id !== feed.session) return;
      if (!reply.fresh) take(reply.data, reply.etag);
    } catch (e) {
      if (id !== feed.session) return;
      if (!handled(e)) {
        Object.assign(feed, { status: "error", error: e.status === 404 ? "missing" : reason(e) });
        renderFeed();
        if (e.status === 404) return;
      }
    }
    schedule("feed", pollFeed, FEED_EVERY_MS);
  }

  function entryKeys(items) {
    const keys = [];
    for (const item of items) {
      if (item.type === "run") keys.push(...item.entries.map((e) => e.key));
      else keys.push(item.key);
    }
    return keys;
  }

  const feedShown = () => !$("feed").hidden;

  function take(data, etag) {
    const known = feed.data !== null;
    let fresh = 0;
    for (const key of entryKeys(data.items)) {
      if (!feed.seen.has(key)) {
        feed.seen.add(key);
        if (known) fresh += 1;
      }
    }
    Object.assign(feed, { data, etag, status: "ok" });
    if (fresh && !(feed.following && feedShown())) feed.fresh += fresh;
    renderFeed();
    renderLive();
  }

  function atBottom(box) {
    return box.scrollTop + box.clientHeight >= box.scrollHeight - 4;
  }

  $("feed").addEventListener("scroll", () => {
    const box = $("feed");
    if (!feedShown() || feed.status !== "ok") return;
    feed.scrollTop = box.scrollTop;
    const following = atBottom(box);
    if (following !== feed.following || (following && feed.fresh)) {
      feed.following = following;
      if (following) feed.fresh = 0;
      renderNew();
      renderLive();
    }
  });

  function toBottom() {
    const box = $("feed");
    box.scrollTop = box.scrollHeight;
    feed.following = true;
    feed.fresh = 0;
    feed.scrollTop = box.scrollTop;
    renderNew();
    renderLive();
  }

  function msg(title, ...rest) {
    return h("div", { class: "msg" }, title && h("strong", { text: title }), ...rest);
  }

  function renderFeed(viewChanged = false) {
    const box = $("feed");
    box.classList.toggle("stale", disconnected);
    if (!feed.session) {
      return box.replaceChildren(msg(
          "Select a session.",
          list.seen
            ? "Sessions working now, or open in Claude Code and active in the last 5 minutes, have an orange dot; sessions open but idle longer have an orange ring."
            : "Sessions active in the last 5 minutes have an orange dot."
        ));
    }
    if (feed.status === "loading") return box.replaceChildren(...skeleton(5));
    if (feed.status === "error") {
      if (feed.error === "missing") {
        return box.replaceChildren(
          msg(`No session ${feed.session}.`, "It has no transcript and is not in the injection log.")
        );
      }
      return box.replaceChildren(msg("Could not load this session.", feed.error, retryButton(pollFeed)));
    }
    const focusKey = document.activeElement && box.contains(document.activeElement) ? document.activeElement.dataset.rk : null;
    const shown = feedShown();
    const top = box.scrollTop;
    const data = feed.data;
    // The banner rides with the sticky header: a following feed sits at its bottom.
    const parts = [
      h(
        "div",
        { class: "fsticky" },
        feedHead(data.header),
        disconnected && h("div", { class: "banner", role: "status" }, "bog serve is not answering; retrying.")
      ),
    ];
    if (!data.header.transcript) {
      parts.push(h("div", { class: "banner" }, "Transcript not found; explicit recalls, saves and subagent runs are not shown."));
    }
    if (!data.items.length) {
      parts.push(h("div", { class: "msg" }, "No recalls, captured memories or subagent runs in this session."));
    } else {
      parts.push(...feedItems(data.items));
    }
    parts.push(h("div", { id: "fnew", class: "newslot", "aria-live": "polite" }));
    box.replaceChildren(...parts);
    renderNew();
    const rows = box.querySelectorAll(".rv");
    const focus = focusKey ? [...rows].find((r) => r.dataset.rk === focusKey) : null;
    const stop = focus || rows[0];
    if (stop) stop.tabIndex = 0;
    if (!shown) return;
    if (!feed.placed) place(box);
    else if (viewChanged && view.hl) place(box);
    else if (feed.following) box.scrollTop = box.scrollHeight;
    else box.scrollTop = top;
    if (focus) focus.focus({ preventScroll: true });
  }

  /** Where a session opens: at an entry the URL highlights, else at its newest entries, following. */
  function place(box) {
    feed.placed = true;
    const target = view.hl ? box.querySelector(`[data-at="${CSS.escape(view.hl)}"]`) : null;
    if (target) {
      feed.following = false;
      target.scrollIntoView({ block: "center" });
    } else {
      feed.following = true;
      box.scrollTop = box.scrollHeight;
    }
    feed.scrollTop = box.scrollTop;
  }

  function feedHead(hd) {
    const toggle = h("input", { type: "checkbox", id: "subtog", checked: view.subs });
    toggle.addEventListener("change", () => go({ subs: toggle.checked }, true));
    const where = [hd.cwd, hd.branch].filter(Boolean).join(" · ");
    const started = date(hd.started);
    const last = date(hd.last_active);
    const times = [`Started ${dayTime(started)}`];
    if (last) times.push(`last activity ${lastTime(last, started)}`);
    times.push(`session ${hd.session}`);
    const inSubs = hd.auto_subagent_runs ? ` (${hd.auto_subagent_runs} in subagents)` : "";
    const auto = hd.auto_runs
      ? `Auto-recall ran ${plural(hd.auto_runs, "time", "times")}${inSubs}, delivered ${hd.auto_delivered}.`
      : "No bog hook ran in this session.";
    return h(
      "div",
      { class: "fhead" },
      h(
        "div",
        { class: "bar" },
        h("h2", { text: hd.repo || hd.cwd || `Session ${short(hd.session)}` }),
        h("label", { class: "tog" }, toggle, " Show subagents with no recall")
      ),
      where && h("p", { class: "mono", text: where }),
      hd.first_prompt && h("p", { class: "q", text: hd.first_prompt }),
      h("p", { text: times.join(" · ") }),
      h("p", { text: auto })
    );
  }

  function itemTime(item) {
    return date(item.type === "run" ? item.started || item.ended : item.at);
  }

  function feedItems(items) {
    const out = [];
    let hidden = 0;
    let day = null;
    for (const item of items) {
      if (item.type === "run" && !item.entries.length && !item.running && !view.subs) {
        hidden += 1;
        continue;
      }
      const at = itemTime(item);
      if (at && (day === null || !sameDay(at, day))) {
        day = at;
        out.push(h("div", { class: "day", text: dayName(at) }));
      }
      out.push(item.type === "run" ? runEl(item, at) : entryEl(item, at));
    }
    if (hidden) out.push(h("div", { class: "day", text: `${plural(hidden, "subagent run", "subagent runs")} with no recall` }));
    return out;
  }

  function argument(e) {
    if (e.argument === null) return null;
    if (e.action === "search") return `"${e.argument}"`;
    if (e.action === "get") return `bog:${e.argument}`;
    return e.argument;
  }

  function what(e, nestedAt) {
    const [cls, word] = BADGES[e.badge] || ["s", e.badge];
    const arg = argument(e);
    // Inside its run the run names the subagent; on the timeline the entry must.
    const agent = !nestedAt && e.agent_type ? ` · subagent ${e.agent_type}` : "";
    return h(
      "div",
      { class: "what rv", tabindex: "-1", "data-rk": e.key },
      h("span", { class: `badge ${cls}`, text: `${word} · ${ACTIONS[e.action] || e.action}${agent}` }),
      arg !== null && h("span", { class: "mono", text: arg }),
      e.latency_ms !== null && h("span", { class: "meta", text: latency(e.latency_ms, e.action) }),
      nestedAt && h("span", { class: "meta mono", text: clock(nestedAt) })
    );
  }

  function nothing(e) {
    if (e.state === "waiting") return "Waiting for result.";
    if (e.state === "no-result") return "No result.";
    // The reason keeps its own final punctuation.
    if (e.state === "error") return e.reason ? `The call failed: ${e.reason}` : "The call failed.";
    if (e.action === "transcripts") return "Transcript text only; no memories.";
    return "Nothing found.";
  }

  function memories(e, expanded) {
    if (!e.memories.length) return h("p", { class: e.state === "error" ? "none fail" : "none", text: nothing(e) });
    return h("ul", { class: "mems" }, e.memories.map((m) => memLine(m, e.at, `${e.key}|${m.id}`, expanded)));
  }

  const highlighted = (e) => Boolean(view.hl) && e.badge === "auto" && e.at === view.hl;

  function entryEl(e, at) {
    return h(
      "article",
      { class: highlighted(e) ? "entry hl" : "entry", "data-at": e.badge === "auto" ? e.at : null },
      h("time", { class: "mono", datetime: e.at, text: at ? clock(at) : "" }),
      h("div", {}, what(e, null), memories(e, feed.expanded))
    );
  }

  function runEl(run, at) {
    const started = date(run.started);
    const ended = date(run.ended);
    let span = "";
    if (run.running) span = "running";
    else if (started) span = `${hm(started)}–${ended ? hm(ended) : ""}`;
    const head = h(
      "div",
      { class: "what rv", tabindex: "-1", "data-rk": run.key },
      h("span", { class: "badge s", text: `Subagent · ${run.agent_type || "unknown"}` }),
      run.description && h("span", { class: "desc", text: run.description }),
      span && h("span", { class: "meta", text: span }),
      !run.entries.length && h("span", { class: "meta", text: "· no recall" })
    );
    const nested = run.entries.length
      ? h(
          "div",
          { class: "nested" },
          run.entries.map((e) =>
            h(
              "div",
              { class: highlighted(e) ? "hl" : null, "data-at": e.badge === "auto" ? e.at : null },
              what(e, date(e.at)),
              memories(e, feed.expanded)
            )
          )
        )
      : null;
    return h(
      "article",
      { class: "entry" },
      h("time", { class: "mono", datetime: run.started, text: at ? clock(at) : "" }),
      h("div", { class: "sub" }, head, nested)
    );
  }

  function memLine(m, at, key, expanded) {
    if (m.status === "missing") {
      return h(
        "li",
        { class: "mem rv", tabindex: "-1", "data-rk": key },
        h("span", { class: "mono", text: `bog:${m.id}` }),
        h("span", { class: "s" }, "Not in the store"),
        h("span", { class: "st", text: "missing" })
      );
    }
    const open = expanded.has(key);
    return h(
      "li",
      { class: "mem rv", tabindex: "-1", "data-rk": key, "data-m": m.id, "aria-expanded": String(open) },
      h("button", { class: "id mono", type: "button", tabindex: "-1", "data-open": m.id, text: `bog:${m.id}` }),
      h(
        "span",
        { class: "s" },
        h("span", { class: "k", text: `${m.kind} · ${age(m.created, at)}` }),
        ` ${m.summary || m.title}`
      ),
      m.status !== "current" && h("span", { class: "st", text: m.status }),
      open && h("div", { class: "body mono", text: m.body || "(no body)" })
    );
  }

  function renderNew() {
    const slot = $("fnew");
    if (!slot) return;
    if (feed.fresh && feedShown()) {
      const button = h("button", { class: "newbtn", type: "button", "aria-label": "Jump to newest recalls", onclick: toBottom });
      button.textContent = `${plural(feed.fresh, "new recall", "new recalls")} ↓`;
      slot.replaceChildren(button);
    } else slot.replaceChildren();
  }

  /** Session names in the panel's links come from the list. */
  function renderFeedNames() {
    if (panel.status === "ok") renderPanel();
  }

  // Clicks and keys in the feed and the search results.
  function openFrom(row, box, id) {
    panelOpener = { box: box.id, rk: row.dataset.rk };
    go({ memory: id });
  }

  function onMemClick(ev, expanded, rerender) {
    const opener = ev.target.closest("[data-open]");
    if (opener) {
      openFrom(opener.closest(".rv"), ev.currentTarget, opener.dataset.open);
      return;
    }
    if (ev.target.closest(".body")) return;
    const li = ev.target.closest(".mem[data-m]");
    if (li) toggle(li, expanded, rerender);
  }

  function toggle(li, expanded, rerender) {
    const key = li.dataset.rk;
    if (expanded.has(key)) expanded.delete(key);
    else expanded.add(key);
    li.focus({ preventScroll: true });
    rerender(key);
  }

  function onMemKey(ev, box, expanded, rerender) {
    const row = ev.target.closest(".rv");
    if (!row) return;
    if (ev.key === "Enter" && row.matches(".mem[data-m]")) {
      ev.preventDefault();
      toggle(row, expanded, rerender);
    } else if (ev.key === "o" && row.dataset.m) {
      ev.preventDefault();
      openFrom(row, box, row.dataset.m);
    } else rove(ev, [...box.querySelectorAll(".rv")], row);
  }

  /** Re-render the feed with the toggled row where it was, so a following feed does not jump to its bottom. */
  function renderKeeping(key) {
    const box = $("feed");
    const rowTop = () => box.querySelector(`[data-rk="${CSS.escape(key)}"]`)?.getBoundingClientRect().top;
    const before = rowTop();
    renderFeed();
    const after = rowTop();
    if (before === undefined || after === undefined || !feedShown()) return;
    box.scrollTop += after - before;
    feed.scrollTop = box.scrollTop;
    const following = atBottom(box);
    if (following !== feed.following) {
      feed.following = following;
      renderNew();
      renderLive();
    }
  }

  $("feed").addEventListener("click", (ev) => onMemClick(ev, feed.expanded, renderKeeping));
  $("feed").addEventListener("keydown", (ev) => onMemKey(ev, $("feed"), feed.expanded, renderKeeping));

  // --- the live indicator ----------------------------------------------------------------

  function renderLive() {
    const live = $("live");
    let state = null;
    if (!feed.session) state = null;
    else if (disconnected) state = ["disc", "Disconnected"];
    else if (!feed.data) state = null;
    else if (feed.fresh) state = ["live", `${feed.fresh} new`];
    else if (isLive(feed.data.header, feed.data.header.sees_instances)) state = ["live", "Live"];
    else if (feed.data.header.running === "idle") state = ["open", "Open, idle"];
    else state = ["idle", "Idle"];
    live.hidden = state === null;
    if (state) {
      live.dataset.s = state[0];
      $("livetxt").textContent = state[1];
    }
  }

  // --- search ----------------------------------------------------------------------------

  // `resume`: whether the feed was following when the search replaced it.
  const search = { q: null, data: null, status: "off", error: "", expanded: new Set(), resume: false };

  async function showSearch(q) {
    const feedBox = $("feed");
    const results = $("results");
    $("search").value = q === null ? "" : q;
    if (q === null) {
      search.status = "off";
      const wasHidden = feedBox.hidden;
      results.hidden = true;
      feedBox.hidden = false;
      if (wasHidden && feed.status === "ok") {
        if (!feed.placed) renderFeed();
        else if (search.resume) toBottom();
        else feedBox.scrollTop = feed.scrollTop;
      }
      renderNew();
      renderLive();
      return;
    }
    if (!feedBox.hidden) {
      feed.scrollTop = feedBox.scrollTop;
      search.resume = feed.following;
      feed.following = false;
    }
    feedBox.hidden = true;
    results.hidden = false;
    Object.assign(search, { q, data: null, error: "", expanded: new Set() });
    if (!q.trim()) {
      search.status = "empty";
      return renderResults();
    }
    search.status = "loading";
    renderResults();
    try {
      const reply = await api(`/api/search?q=${encodeURIComponent(q)}`);
      if (search.q !== q) return;
      Object.assign(search, { data: reply.data, status: "ok" });
    } catch (e) {
      if (search.q !== q) return;
      handled(e);
      Object.assign(search, { status: "error", error: reason(e) });
    }
    renderResults();
  }

  function renderResults() {
    const box = $("results");
    const q = search.q;
    const title = search.status === "empty" ? "Search memories" : `Memories matching “${q}”`;
    const back = view.session
      ? h("p", {}, h("a", { href: "#", onclick: (ev) => (ev.preventDefault(), go({ q: null })) }, "Back to session"))
      : null;
    const head = h("div", { class: "fhead" }, h("h2", { text: title }), back);
    if (search.status === "empty") {
      return box.replaceChildren(head, msg(null, "Type a query and press Enter. Searches current memories by their text."));
    }
    if (search.status === "loading") return box.replaceChildren(head, ...skeleton(4));
    if (search.status === "error") {
      return box.replaceChildren(head, msg("Search failed.", search.error, retryButton(() => showSearch(q))));
    }
    const hits = search.data.hits;
    if (!hits.length) return box.replaceChildren(head, h("div", { class: "msg" }, "No memories match ", h("b", { text: q }), "."));
    const now = new Date().toISOString();
    const capped = hits.length >= search.data.limit ? h("p", { class: "meta", text: `showing the first ${hits.length}` }) : null;
    const focusKey = document.activeElement && box.contains(document.activeElement) ? document.activeElement.dataset.rk : null;
    box.replaceChildren(
      head,
      h(
        "article",
        { class: "entry" },
        h("time", { class: "mono", text: plural(hits.length, "hit", "hits") }),
        h("div", {}, h("ul", { class: "mems" }, hits.map((m) => memLine(m, now, `s|${m.id}`, search.expanded))), capped)
      )
    );
    const rows = box.querySelectorAll(".rv");
    const focus = focusKey ? [...rows].find((r) => r.dataset.rk === focusKey) : null;
    if (focus || rows[0]) (focus || rows[0]).tabIndex = 0;
    if (focus) focus.focus({ preventScroll: true });
  }

  $("results").addEventListener("click", (ev) => onMemClick(ev, search.expanded, renderResults));
  $("results").addEventListener("keydown", (ev) => onMemKey(ev, $("results"), search.expanded, renderResults));

  $("search").addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") {
      ev.preventDefault();
      go({ q: $("search").value });
    } else if (ev.key === "Escape") {
      ev.preventDefault();
      ev.stopPropagation();
      if (view.q !== null) go({ q: null });
      $("search").blur();
    }
  });

  // --- the memory panel --------------------------------------------------------------------

  const panel = { id: null, data: null, status: "closed", error: "" };
  let panelOpener = null; // the feed or result row that opened the panel

  async function openPanel(id) {
    if (!id) {
      const inside = $("panel").contains(document.activeElement);
      Object.assign(panel, { id: null, data: null, status: "closed" });
      renderPanel();
      if (inside) returnFocus();
      panelOpener = null;
      return;
    }
    Object.assign(panel, { id, data: null, status: "loading" });
    renderPanel();
    try {
      const reply = await api(`/api/memories/${encodeURIComponent(id)}`);
      if (panel.id !== id) return;
      Object.assign(panel, { data: reply.data, status: "ok" });
    } catch (e) {
      if (panel.id !== id) return;
      handled(e);
      Object.assign(panel, { status: "error", error: e.status === 404 ? "missing" : reason(e) });
    }
    renderPanel();
  }

  const shownRows = (box) => [...box.querySelectorAll(".rv")].filter((r) => r.getClientRects().length);

  /** Closing the panel from inside it puts focus back on the row that opened it; when that row
   * is gone or hidden, on the feed's current or first visible row, so focus never falls to the body. */
  function returnFocus() {
    let box = panelOpener && $(panelOpener.box);
    let row = box && shownRows(box).find((r) => r.dataset.rk === panelOpener.rk);
    if (!row) {
      box = $("feed");
      const rows = shownRows(box);
      row = rows.find((r) => r.tabIndex === 0) || rows[0];
    }
    if (!row) return;
    for (const r of box.querySelectorAll(".rv")) r.tabIndex = r === row ? 0 : -1;
    row.focus();
  }

  function link(text, onclick, mono = false) {
    return h("a", { href: "#", class: mono ? "mono" : null, onclick: (ev) => (ev.preventDefault(), onclick()) }, text);
  }

  const memLink = (id) => link(`bog:${id}`, () => go({ memory: String(id) }), true);

  function sessionName(id) {
    const row = list.rows.find((r) => r.session === id);
    return row ? rowName(row) : `session ${short(id)}`;
  }

  function renderPanel() {
    const box = $("panel");
    box.hidden = panel.status === "closed";
    if (box.hidden) return box.replaceChildren();
    const close = h("button", { class: "close", type: "button", "aria-label": "Close memory", onclick: () => go({ memory: null }) }, "×");
    const head = (title) => h("div", { class: "ph" }, h("h3", { text: title }), close);
    if (panel.status === "loading") return box.replaceChildren(head(`bog:${panel.id}`), ...skeleton(3));
    if (panel.status === "error") {
      const text = panel.error === "missing" ? `No memory bog:${panel.id}.` : "Could not load this memory.";
      const detail = panel.error === "missing" ? "It is neither in the store nor retired." : panel.error;
      return box.replaceChildren(head(`bog:${panel.id}`), msg(null, text, " ", detail, retryButton(() => openPanel(panel.id))));
    }
    const m = panel.data;
    const rows = [];
    const add = (term, ...value) => rows.push(h("dt", { text: term }), h("dd", {}, ...value));
    if (m.status === "superseded" && m.superseded_by !== null) add("Status", "superseded by ", memLink(m.superseded_by));
    else if (m.status === "retired") add("Status", "retired (replaced by a rebuild of extracted lessons)");
    else add("Status", m.status);
    add("Layer", m.layer);
    const created = new Date(m.created);
    add("Created", `${dayTime(created)} · ${age(m.created, new Date().toISOString())} ago`);
    add("Scopes", h("span", { class: "mono", text: m.scope.length ? m.scope.join(", ") : "none" }));
    if (m.captured_from) {
      const from = m.captured_from;
      add("Captured from", "session ", link(short(from), () => go({ session: from, q: null, hl: null }), true));
    }
    if (typeof m.source.span_end === "string") add("Span end", h("span", { class: "mono", text: m.source.span_end }));
    if (typeof m.source.provenance === "string") add("Provenance", m.source.provenance);
    const chain = m.chain === null
      ? [h("span", { class: "meta", text: "The chain loops." })]
      : m.chain.length <= 1
        ? [h("span", { class: "cur", text: `bog:${m.id}` }), h("span", { class: "meta", text: "no other versions" })]
        : m.chain.flatMap((c, i) => [
            i ? " → " : null,
            c.id === m.id ? h("span", { class: "cur", text: `bog:${c.id}` }) : memLink(c.id),
          ]);
    const delivered = m.delivered.length
      ? h(
          "div",
          { class: "links" },
          m.delivered.map((d) =>
            link(
              `${sessionName(d.session)} · ${dayTime(new Date(d.at)).toLowerCase()} · ${EVENTS[d.event] || d.event}` +
                (d.agent_type ? ` · subagent ${d.agent_type}` : ""),
              () => go({ session: d.session, hl: d.at, q: null })
            )
          )
        )
      : h("span", { class: "meta", text: "Not auto-recalled yet." });
    box.replaceChildren(
      head(`bog:${m.id} · ${m.kind}`),
      h("dl", {}, rows),
      h("section", {}, h("h4", { text: "Title" }), h("p", { text: m.title })),
      m.summary && h("section", {}, h("h4", { text: "Summary" }), h("p", { text: m.summary })),
      h("section", {}, h("h4", { text: "Body" }), h("pre", { text: m.body || "(no body)" })),
      h("section", {}, h("h4", { text: "Chain" }), h("div", { class: "chain mono" }, chain)),
      h("section", {}, h("h4", { text: "Auto-recalled in" }), delivered)
    );
  }

  // --- keys anywhere -------------------------------------------------------------------------

  document.addEventListener("keydown", (ev) => {
    const typing = ev.target instanceof HTMLInputElement;
    if (ev.key === "/" && !typing) {
      ev.preventDefault();
      $("search").focus();
    } else if (ev.key === "Escape" && view.memory && !ev.defaultPrevented) {
      go({ memory: null });
    }
  });

  // --- start --------------------------------------------------------------------------------

  renderSessions();
  apply(true);
  pollSessions();
})();
