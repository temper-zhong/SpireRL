'use strict';
const $ = (s) => document.querySelector(s);
const colors = [
  '#c77a47',
  '#428869',
  '#527faa',
  '#68a9b9',
  '#8a719c',
  '#bb8798',
  '#b89754',
  '#507e73',
  '#888a51',
];
const armColors = {
  IRONCLAD_A: colors[0],
  THE_SILENT_A: colors[1],
  DEFECT_A: colors[2],
  DEFECT_B: colors[3],
  WATCHER_A: colors[4],
  WATCHER_B: colors[5],
};
const pages = { overview: '训练总览', search: '新模型训练', evaluation: '固定种子评估', diagnostics: 'PPO 诊断' };
const groupName = { main: '角色主训练', lr: '学习率实验' };
const phaseName = {
  training: '训练中',
  launching: '启动中',
  stopping: '正在停止',
  complete: '已完成',
  starting: '等待数据',
  stale: '心跳超时',
  retrying: '重试中',
  failed: '失败',
  stopped: '已停止',
  evaluating: '评估中',
};
const metrics = {
  mean_floor: ['平均结束楼层', '层', 2],
  act2: ['第二幕到达率', '%', 2],
  act3: ['第三幕到达率', '%', 3],
  truncated: ['截断率', '%', 2],
  wins: ['通关次数', '局', 0],
  win_rate: ['通关率', '%', 4],
  max_floor: ['最高楼层', '层', 0],
  mean_steps: ['平均每局步数', '步', 1],
  approx_kl: ['近似 KL 散度', '', 5],
  clip_fraction: ['裁剪比例', '%', 2],
  vf_loss: ['价值损失', '', 4],
  pg_loss: ['策略损失', '', 5],
  normalized_entropy: ['归一化策略熵', '', 4],
  entropy: ['策略熵', '', 4],
  explained_variance: ['解释方差', '', 4],
  early_stop: ['提前停止', '', 0],
  lr: ['学习率', '', 6],
  total_reward: ['单局总奖励', '', 2],
  reward_mean: ['PPO 输入奖励均值', '', 4],
  reward_std: ['PPO 输入奖励标准差', '', 4],
  mean_advantage: ['优势均值', '', 4],
  std_advantage: ['优势标准差', '', 4],
  final_floor: ['结束楼层', '层', 0],
  steps_per_second: ['采样速度', '步/秒', 0],
  mean_floor_100: ['近百局平均楼层', '层', 2],
  act2_rate_100: ['近百局第二幕到达率', '%', 2],
  win_rate_100: ['近百局通关率', '%', 2],
  invalid_action_count: ['无效动作数', '次', 0],
};
const icons = {
  grid: '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
  target: '<circle cx="12" cy="12" r="8.5"/><circle cx="12" cy="12" r="4.5"/><circle cx="12" cy="12" r="1"/>',
  pulse: '<path d="M2 12h5l3-8 4 16 3-8h5"/>',
  chart: '<path d="M3 4v16h18M6 15l4-5 4 2 6-7"/>',
  flag: '<path d="M5 21V4c5-4 8 4 15 0v10c-7 4-10-4-15 0"/>',
  layers: '<path d="m12 3 9 5-9 5-9-5zM3 12l9 5 9-5M3 16l9 5 9-5"/>',
  trophy:
    '<path d="M7 3h10v6a5 5 0 0 1-10 0zM7 5H3v2a5 5 0 0 0 5 5M17 5h4v2a5 5 0 0 1-5 5M12 14v5m-4 2h8m-6-2h4"/>',
  steps: '<path d="m13 2-9 12h7l-1 8 10-13h-8z"/>',
  check: '<path d="M20 11v1a8 8 0 1 1-5-7.4M9 10l3 3 8-8"/>',
  database:
    '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v7c0 4 16 4 16 0V5M4 12v6c0 4 16 4 16 0v-6"/>',
  panel: '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M9 4v16"/>',
  refresh: '<path d="M20 7v5h-5M4 17v-5h5M5 9a7.5 7.5 0 0 1 13-4l2 3M4 16l2 3a7.5 7.5 0 0 0 13-4"/>',
  clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
  filter: '<path d="M3 6h18M6 12h12m-9 6h6"/>',
  chevron: '<path d="m9 5 7 7-7 7"/>',
  close: '<path d="m6 6 12 12M6 18 18 6"/>',
};
const icon = (k) => `<i data-icon="${k}" aria-hidden="true"></i>`;
function paintIcons(root = document) {
  root
    .querySelectorAll('i[data-icon]:empty')
    .forEach(
      (el) =>
        (el.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true">${icons[el.dataset.icon] || ''}</svg>`)
    );
}
const esc = (v) =>
  String(v ?? '').replace(
    /[&<>"']/g,
    (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]
  );
const valid = Number.isFinite;
const num = (n, d = 0) =>
  valid(n) ? n.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d }) : '—';
const percent = (a, b, d = 2) => (valid(a) && valid(b) && b > 0 ? num((100 * a) / b, d) + '%' : '—');
const date = (n) => (valid(n) ? new Date(n * 1000).toLocaleString('zh-CN', { hour12: false }) : '—');
const color = (id, i = 0) => armColors[id] || colors[(i + 2) % colors.length];
const badge = (p) => `<span class="badge ${esc(p)}">${esc(phaseName[p] || p || '等待数据')}</span>`;
const sum = (items, key) =>
  items.length && items.every((r) => valid(r[key])) ? items.reduce((n, r) => n + r[key], 0) : null;
const compact = (n) =>
  !valid(n) ? '—' : n >= 1e8 ? num(n / 1e8, 2) + ' 亿' : n >= 1e4 ? num(n / 1e4, 1) + ' 万' : num(n);
function select(id, label, options, value, ico = '') {
  return `<label class="select-wrap">${ico ? icon(ico) : ''}<select aria-label="${esc(label)}" id="${id}">${options.map(([k, t]) => `<option value="${esc(k)}" ${String(k) === String(value) ? 'selected' : ''}>${esc(t)}</option>`).join('')}</select></label>`;
}
const chartKeys = ['mean_floor', 'act2', 'act3', 'truncated', 'wins', 'win_rate', 'max_floor', 'mean_steps'];
function metric(row, key) {
  if (!row) return null;
  if (['act2', 'act3', 'truncated', 'win_rate'].includes(key)) {
    const n = row[key === 'win_rate' ? 'wins' : key];
    return valid(n) && row.games > 0 ? (100 * n) / row.games : null;
  }
  if (!valid(row[key])) return null;
  return ['clip_fraction', 'act2_rate_100', 'win_rate_100'].includes(key) ? 100 * row[key] : row[key];
}
const val = (n, key) => (valid(n) ? num(n, metrics[key][2]) + metrics[key][1] : '—');
const empty = (text) => `<div class="empty">${esc(text)}</div>`;
const hashPage = () => (Object.hasOwn(pages, location.hash.slice(1)) ? location.hash.slice(1) : 'overview');
const state = {
  page: hashPage(),
  scope: 'all',
  trend: 'main',
  evalGroup: 'main',
  stage: 'latest',
  metric: 'mean_floor',
  evalMetric: 'mean_floor',
  searchMetric: 'mean_floor',
  family: 'lr',
  diagMetric: 'approx_kl',
  auto: true,
};
let data = null,
  searchRun = null,
  searchControlBusy = false,
  diagnostic = null,
  requestId = 0,
  chartSpec = null,
  timer = null,
  dialogArm = null,
  errorText = '';
const hidden = new Set();
const pendingArms = new Set();
let followUpTimer = null;
let pinnedPointId = null;
let chartPointer = null;
const roleNames = { IRONCLAD: '铁甲战士', THE_SILENT: '静默猎手', DEFECT: '故障机器人', WATCHER: '观者' };
const gameAxis = { xLabel: '累计训练局数', gameCounts: true };
const gameTick = (x) => (x >= 10000 && x % 1000 === 0 ? x / 10000 + '万局' : num(x) + '局');
function gameTicks(first, last, px) {
  const width = px(last) - px(first);
  if (width < 65) return [first];
  const interval = (last - first) / Math.floor(width / 65);
  const power = 10 ** Math.floor(Math.log10(interval));
  const step = Math.max(1, ([1, 2, 5, 10].find((k) => k * power >= interval) || 10) * power);
  const endpoint = (x) => {
    const unit = Math.max(1, step / 10);
    const rounded = Math.round(x / unit) * unit;
    return Math.abs(px(rounded) - px(x)) < 1 ? rounded : x;
  };
  const ticks = [endpoint(first)];
  const end = endpoint(last);
  for (let x = Math.ceil(first / step) * step; x < end; x += step) {
    if (px(x) - px(ticks.at(-1)) >= 57 && px(end) - px(x) >= 57) ticks.push(x);
  }
  ticks.push(end);
  return ticks;
}
function drawChart() {
  const node = $('#plot');
  if (!node || !chartSpec) return;
  const { series, key, xLabel, gameCounts } = chartSpec;
  const keyOf = (s) => `${state.page}/${chartSpec.family}/${s.id}`;
  const active = series.filter((s) => !hidden.has(keyOf(s)));
  $('#legend').innerHTML = series
    .map(
      (s) =>
        `<button data-line="${esc(s.id)}" aria-pressed="${!hidden.has(keyOf(s))}" title="显示或隐藏${esc(s.name)}"><span class="swatch" style="--c:${s.color}"></span>${esc(s.name)}</button>`
    )
    .join('');
  $('#legend')
    .querySelectorAll('button')
    .forEach(
      (b) =>
        (b.onclick = () => {
          const k = keyOf({ id: b.dataset.line });
          hidden.has(k) ? hidden.delete(k) : hidden.add(k);
          drawChart();
        })
    );
  const drawable = (p) => valid(p.x) && valid(p.y);
  const points = active.flatMap((s) => s.points.filter(drawable));
  if (!points.length) {
    pinnedPointId = null;
    node.innerHTML = empty(series.length && !active.length ? '选择图例以显示曲线' : '当前报告尚无这项指标');
    return;
  }
  const width = Math.max(230, Math.floor(node.getBoundingClientRect().width)),
    height = state.page === 'overview' ? 202 : 240;
  const xs = [...new Set(points.map((p) => p.x))].sort((a, b) => a - b);
  const first = xs[0], last = xs.at(-1);
  // A first checkpoint can differ by just one game between branches.
  const padding = gameCounts ? Math.max(0, (last * 0.04 - (last - first)) / 2) : 0;
  const x0 = Math.max(0, first - padding), x1 = last + padding;
  let y0 = Infinity,
    y1 = -Infinity;
  for (const point of points) {
    y0 = Math.min(y0, point.y);
    y1 = Math.max(y1, point.y);
  }
  const span = y1 - y0 || Math.abs(y1) * 0.12 || 1;
  const raw = Math.max(span / 4, metrics[key][2] === 0 ? 1 : 0),
    power = 10 ** Math.floor(Math.log10(raw)),
    step = ([1, 2, 2.5, 5, 10].find((k) => k * power >= raw) || 10) * power;
  y0 = Math.floor(y0 / step) * step;
  y1 = Math.ceil(y1 / step) * step;
  if (y0 === y1) y1 += step;
  const dp = Math.max(0, -Math.floor(Math.log10(step)) + (String(step / power).includes('.') ? 1 : 0));
  const yTicks = Array.from({ length: Math.round((y1 - y0) / step) + 1 }, (_, i) => y0 + step * i);
  const left = Math.max(30, ...yTicks.map((y) => num(y, dp).length * 6.5 + 9)),
    right = gameCounts ? 33 : 14,
    top = 12,
    bottom = 23;
  const px = (x) =>
    x1 === x0 ? (width + left - right) / 2 : left + ((x - x0) / (x1 - x0)) * (width - left - right);
  const py = (y) => top + ((y1 - y) / (y1 - y0)) * (height - bottom - top);
  let svg = yTicks
    .map(
      (y) =>
        `<line class="gridline" x1="${left}" x2="${width - right}" y1="${py(y)}" y2="${py(y)}"/><text text-anchor="end" x="${left - 7}" y="${py(y) + 3}">${num(y, dp)}</text>`
    )
    .join('');
  const labels = Math.min(xs.length, Math.max(2, Math.min(9, Math.floor((width - left) / 49))));
  const ticks = gameCounts ? gameTicks(first, last, px) : Array.from(
    { length: labels },
    (_, i) => xs[labels === 1 ? 0 : Math.round((i * (xs.length - 1)) / (labels - 1))]
  );
  svg += ticks
    .map(
      (x) =>
        `<text x="${px(x)}" y="${height - 4}" text-anchor="middle">${gameCounts ? gameTick(x) : x}</text>`
    )
    .join('');
  const marks = [];
  const arms = data?.groups.find((g) => g.kind === chartSpec.family)?.arms;
  for (const s of active) {
    const role = arms?.find((a) => a.id === s.id)?.role || s.id.replace(/_(legacy|v2)$/, '').toUpperCase();
    const name = roleNames[role] && !s.name.includes(roleNames[role]) ? roleNames[role] + ' · ' + s.name : s.name;
    let path = '',
      pen = false;
    for (const [index, p] of s.points.entries()) {
      if (!drawable(p)) {
        pen = false;
        continue;
      }
      const x = px(p.x), y = py(p.y);
      const pointId = p.pinKey ?? `${p.x}/${p.stage ?? index}`;
      marks.push({ s, p, x, y, name, id: `${keyOf(s)}/${key}/${pointId}` });
      path += (pen ? 'L' : 'M') + x.toFixed(1) + ' ' + y.toFixed(1) + ' ';
      pen = true;
    }
    svg += `<path d="${path}" fill="none" stroke="${s.color}" stroke-width="${xs.length > 150 ? 1.3 : 2.3}" stroke-linecap="round" stroke-linejoin="round"/>`;
    if (xs.length < 60)
      svg += s.points
        .filter(drawable)
        .map(
          (p) =>
            `<circle cx="${px(p.x)}" cy="${py(p.y)}" r="2.3" fill="white" stroke="${s.color}" stroke-width="1.45"/>`
        )
        .join('');
  }
  node.innerHTML = `<svg tabindex="0" role="group" aria-label="${esc(metrics[key][0])}随${esc(xLabel)}变化。左右键查看同一分支的数据点，上下键切换分支，回车固定，Esc 取消。" aria-describedby="chart-tip" viewBox="0 0 ${width} ${height}" preserveAspectRatio="none">${svg}<g pointer-events="none"><line id="cross" stroke="#8b978e" stroke-dasharray="3 3" y1="${top}" y2="${height - bottom}" visibility="hidden"/><circle id="point-pin" r="8" fill="none" stroke-width="2" visibility="hidden"/><circle id="point-focus" r="5" stroke="white" stroke-width="1.8" visibility="hidden"/></g></svg><div id="chart-tip" class="tip" role="tooltip" hidden></div>`;
  bindChartPoints(node, marks, active, xs, width, height, px);
}

function bindChartPoints(node, marks, active, xs, width, height, px) {
  const { key, xLabel, gameCounts } = chartSpec;
  const canvas = node.querySelector('svg'),
    tip = node.querySelector('.tip'),
    cross = node.querySelector('#cross'),
    focus = node.querySelector('#point-focus'),
    ring = node.querySelector('#point-pin');
  let pinned = marks.find((m) => m.id === pinnedPointId) || null;
  let current = null;

  function marker(el, mark) {
    el.setAttribute('visibility', mark ? 'visible' : 'hidden');
    if (!mark) return;
    el.setAttribute('cx', mark.x);
    el.setAttribute('cy', mark.y);
    el.setAttribute(el === ring ? 'stroke' : 'fill', mark.s.color);
  }
  function pin(mark) {
    pinned = mark;
    pinnedPointId = mark?.id ?? null;
    marker(ring, mark);
  }
  function place(html, x, y) {
    const rect = canvas.getBoundingClientRect();
    tip.innerHTML = html;
    tip.hidden = false;
    const cx = x * rect.width / width, cy = y * rect.height / height;
    const left = cx + 13 + tip.offsetWidth <= rect.width ? cx + 13 : cx - tip.offsetWidth - 13;
    tip.style.left = Math.max(0, Math.min(left, rect.width - tip.offsetWidth)) + 'px';
    tip.style.top = Math.max(0, Math.min(cy - tip.offsetHeight / 2, rect.height - tip.offsetHeight)) + 'px';
    cross.setAttribute('visibility', 'visible');
    cross.setAttribute('x1', x);
    cross.setAttribute('x2', x);
  }
  function showPoint(mark, overlapping = false) {
    current = mark;
    marker(focus, mark);
    canvas.style.cursor = mark ? 'pointer' : '';
    if (!mark) {
      tip.hidden = true;
      cross.setAttribute('visibility', 'hidden');
      return;
    }
    const hint = overlapping ? '重叠点可连续点击切换' : pinned === mark ? '已固定 · 点击空白处取消' : '点击固定';
    place(
      `<strong class="point-name"><i style="background:${mark.s.color}"></i>${esc(mark.name)}</strong>` +
      `<div>${esc(xLabel)}<b>${num(mark.p.x)}${gameCounts ? ' 局' : ''}</b></div>` +
      (mark.p.sample ? `<div>本批样本<b>${num(mark.p.sample)} 局</b></div>` : '') +
      `<div>${esc(metrics[key][0])}<b>${val(mark.p.y, key)}</b></div><small>${hint}</small>`,
      mark.x, mark.y
    );
  }
  function showColumn(x) {
    current = null;
    marker(focus, null);
    canvas.style.cursor = '';
    const stage = gameCounts ? marks.find((m) => m.p.x === x).p.stage : null;
    const lines = active
      .map((s) => [s, s.points.findLast((p) => gameCounts ? p.stage === stage : p.x === x)])
      .filter(([, p]) => p && valid(p.x) && valid(p.y));
    const differentCounts = gameCounts && lines.some(([, p]) => p.x !== x);
    place(
      `<strong>${esc(xLabel)}${differentCounts ? '' : ' ' + num(x) + (gameCounts ? ' 局' : '')}</strong>` +
      lines
        .map(
          ([s, p]) =>
            `<div><span><i class="swatch" style="--c:${s.color}"></i>${esc(s.name)}</span>${differentCounts ? num(p.x) + ' 局 · ' : ''}${val(p.y, key)}</div>`
        )
        .join(''), px(x), 0
    );
  }
  function hitTest(clientX, clientY, radius) {
    const rect = canvas.getBoundingClientRect();
    const scaleX = rect.width / width, scaleY = rect.height / height;
    const x = clientX - rect.left, y = clientY - rect.top;
    const nearby = [];
    for (const m of marks) {
      const dx = m.x * scaleX - x, dy = m.y * scaleY - y;
      const distance = dx * dx + dy * dy;
      if (distance <= radius * radius) nearby.push({ m, distance });
    }
    nearby.sort((a, b) => a.distance - b.distance);
    // Points within one screen pixel can cover each other, especially on the zero line.
    const first = nearby[0]?.m;
    return nearby.map((hit) => hit.m).filter((m) =>
      Math.hypot((m.x - first.x) * scaleX, (m.y - first.y) * scaleY) <= 1
    );
  }
  function hover(clientX, clientY) {
    const hits = hitTest(clientX, clientY, 10);
    if (hits.length) showPoint(hits.includes(pinned) ? pinned : hits[0], hits.length > 1);
    else if (pinned) showPoint(pinned);
    else {
      const rect = canvas.getBoundingClientRect();
      const x = (clientX - rect.left) * width / rect.width;
      showColumn(xs.reduce((best, v) => Math.abs(px(v) - x) < Math.abs(px(best) - x) ? v : best));
    }
  }
  canvas.onpointermove = (e) => {
    if (e.pointerType === 'touch') return;
    chartPointer = { x: e.clientX, y: e.clientY };
    hover(e.clientX, e.clientY);
  };
  canvas.onpointerleave = () => {
    chartPointer = null;
    showPoint(pinned);
  };
  canvas.onclick = (e) => {
    const hits = hitTest(e.clientX, e.clientY, e.pointerType === 'touch' ? 18 : 10);
    const i = hits.indexOf(pinned);
    const next = hits.length > 1 ? hits[(i + 1) % hits.length] : (hits[0] === pinned ? null : hits[0]);
    pin(next ?? null);
    showPoint(pinned, hits.length > 1);
  };
  canvas.onfocus = () => showPoint(pinned || marks.at(-1));
  canvas.onblur = () => showPoint(pinned);
  canvas.onkeydown = (e) => {
    if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Enter', ' ', 'Escape'].includes(e.key)) return;
    e.preventDefault();
    chartPointer = null;
    const mark = current || pinned || marks.at(-1);
    if (e.key === 'Escape') { pin(null); showPoint(null); }
    else if (e.key === 'Enter' || e.key === ' ') { pin(pinned === mark ? null : mark); showPoint(pinned); }
    else if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
      const line = marks.filter((m) => m.s === mark.s);
      const i = line.indexOf(mark) + (e.key === 'ArrowRight' ? 1 : -1);
      showPoint(line[Math.max(0, Math.min(i, line.length - 1))]);
    } else {
      const lines = active.filter((s) => marks.some((m) => m.s === s));
      const i = (lines.indexOf(mark.s) + (e.key === 'ArrowDown' ? 1 : -1) + lines.length) % lines.length;
      const line = marks.filter((m) => m.s === lines[i]);
      showPoint(line.reduce((best, m) => Math.abs(m.x - mark.x) < Math.abs(best.x - mark.x) ? m : best));
    }
  };
  pin(pinned);
  if (chartPointer && canvas.contains(document.elementFromPoint(chartPointer.x, chartPointer.y))) {
    hover(chartPointer.x, chartPointer.y);
  } else showPoint(pinned);
}
function chartPanel(title, description, controls, spec, wide = false) {
  chartSpec = spec;
  return `<section class="panel ${wide ? 'full-chart' : ''}"><div class="panel-head"><div><h2 class="panel-title">${icon('chart')}${esc(title)}</h2><p class="panel-sub">${esc(description)}</p></div><div class="controls">${controls}</div></div><div class="chart-meta"><span>${esc(metrics[spec.key][0])}${metrics[spec.key][1] ? '（' + metrics[spec.key][1] + '）' : ''}</span><span>${esc(spec.xLabel)} →</span></div><div class="plot" id="plot"></div><div class="legend" id="legend" aria-label="图例"></div></section>`;
}
function kpi(label, ico, tone, text, unit, foot, title = '') {
  return `<article class="card" title="${esc(title)}"><div class="k-top"><span class="icon-tile ${tone}">${icon(ico)}</span>${esc(label)}</div><div class="k-val">${esc(text)}<small>${esc(unit)}</small></div><div class="k-foot">${esc(foot)}</div></article>`;
}
function targetPanel(arms) {
  const known = arms.filter((a) => valid(a.target) && a.target > 0),
    goal = sum(known, 'target'),
    done = sum(known, 'attempted');
  const pct = goal && valid(done) ? (100 * done) / goal : null;
  const finished = known.filter((a) => valid(a.attempted) && a.attempted >= a.target).length;
  const dash = Math.min(100, Math.max(0, pct ?? 0));
  return `<section class="panel target"><div class="panel-head"><div><h2 class="panel-title">${icon('target')}总目标进度</h2><p class="panel-sub">按各分支目标局数加权</p></div></div><div class="dial"><svg viewBox="0 0 160 160" aria-hidden="true"><circle cx="80" cy="80" r="72" fill="none" stroke="#7e9681" stroke-width="3" stroke-dasharray="1 6.54"/><circle cx="80" cy="80" r="61" fill="none" stroke="#455e4f" stroke-width="8"/><circle cx="80" cy="80" r="61" pathLength="100" fill="none" stroke="#e7bc82" stroke-width="8" stroke-dasharray="${dash} 100" /></svg><div class="dial-text"><strong>${num(pct, 1)}${valid(pct) ? '%' : ''}</strong><small>目标完成率</small></div></div><div class="target-stats"><div><span>已达标分支</span><strong>${finished} / ${known.length}</strong></div><div><span>剩余训练局数</span><strong>${goal && valid(done) ? num(known.reduce((n, a) => n + Math.max(0, a.target - a.attempted), 0)) : '—'}</strong></div></div></section>`;
}
function table(title, sub, headers, body, count = null, control = '') {
  return `<section class="panel table-panel"><div class="panel-head"><div><h2 class="panel-title">${esc(title)}${count === null ? '' : `<span class="tag">${count}</span>`}</h2><p class="panel-sub">${esc(sub)}</p></div>${control}</div><div class="scroll"><table><thead><tr>${headers.map((t) => `<th scope="col">${esc(t)}</th>`).join('')}</tr></thead><tbody>${body}</tbody></table></div></section>`;
}
function branch(a, i) {
  return `<button class="branch" data-arm="${esc(a.group + '/' + a.id)}" title="查看${esc(a.name)}分支详情"><i class="dot" style="background:${color(a.id, i)}"></i>${esc(a.name)}</button>`;
}
function trainControl(a) {
  const key = a.group + '/' + a.id;
  if (!a.can_train) {
    return '<span class="mini" title="当前实验目录不支持从看板继续训练">—</span>';
  }
  const busy = pendingArms.has(key);
  const on = Boolean(a.training_active);
  const stopping = Boolean(a.training_stopping);
  const label = busy
    ? on || stopping
      ? '停止中…'
      : '开启中…'
    : stopping
      ? '停止中…'
      : on
        ? '训练中'
        : '开启训练';
  return `<button class="train-toggle" type="button" role="switch" aria-checked="${on}" data-train="${esc(key)}" data-next="${on ? 'stop' : 'start'}" ${busy || stopping ? 'disabled' : ''} title="${on ? '点击停止该分支训练' : '点击开启该分支开始训练'}"><span class="switch"></span><span>${label}</span></button>`;
}
const cnum = (v) => `<td class="num">${v}</td>`;
function overview(groups) {
  const arms = groups.flatMap((g) => g.arms);
  const attempted = sum(arms, 'attempted'),
    completed = sum(arms, 'completed'),
    wins = sum(arms, 'wins'),
    steps = sum(arms, 'decisions');
  const active = arms.filter((a) => a.phase === 'training'),
    speed = sum(active, 'steps_s');
  const kpis =
    kpi('累计训练局数', 'layers', 'mint', num(attempted), '局', `${arms.length} 条训练分支 · 含截断局`) +
    kpi(
      '正常终局率',
      'check',
      'blue',
      percent(completed, attempted),
      '',
      `累计截断 ${num(sum(arms, 'truncated'))} 局`
    ) +
    kpi('训练通关', 'trophy', 'gold', num(wins), '局', `累计通关率 ${percent(wins, attempted, 5)}`) +
    kpi(
      '累计决策步数',
      'steps',
      'purple',
      compact(steps),
      '步',
      active.length
        ? valid(speed)
          ? `当前采样 ${num(speed)} 步/秒`
          : '采样速度等待读取下次心跳'
        : '当前无活跃采样',
      num(steps) + ' 步'
    );
  const g = groups.find((g) => g.kind === state.trend) || groups[0];
  const key = state.metric;
  const series = g.arms.map((a, i) => ({
    id: a.id,
    name: a.name,
    color: color(a.id, i),
    points: g.stages.map((s) => ({
      stage: s.index,
      x: s.arms[a.id]?.attempted,
      y: metric(s.arms[a.id]?.training, key),
    })),
  }));
  const filters =
    (groups.length > 1
      ? select(
          'trend',
          '趋势实验组',
          groups.map((x) => [x.kind, groupName[x.kind]]),
          g.kind
        )
      : '') +
    select(
      'metric',
      '趋势指标',
      chartKeys.map((k) => [k, metrics[k][0]]),
      key
    );
  const pending = g.stages.some((s) => s.pending);
  const description = `${groupName[g.kind]} · 每个点显示该训练段的成绩${pending ? ' · 正在汇总逐局指标' : ''}`;
  const trend = chartPanel('训练表现趋势', description, filters, {
    series,
    key,
    ...gameAxis,
    family: g.kind,
  });
  const rows = arms
    .map((a) => {
      const i = groups.find((g) => g.kind === a.group).arms.indexOf(a);
      const progress = percent(a.attempted, a.target, 1);
      return `<tr><td>${branch(a, i)}</td><td>${badge(a.phase)}</td>${cnum(num(a.attempted))}<td><span class="progress-cell"><span class="track"><span style="width:${a.target ? Math.min(100, (100 * a.attempted) / a.target) : 0}%"></span></span><span class="num">${progress}</span></span></td>${cnum(num(a.wins))}${cnum(percent(a.truncated, a.attempted))}${cnum(num(a.end_updates))}<td class="train-cell">${trainControl(a)}</td><td><button class="view-more" data-arm="${a.group}/${esc(a.id)}" aria-label="查看${esc(a.name)}详情">${icon('chevron')}</button></td></tr>`;
    })
    .join('');
  return (
    `<div class="kpis">${kpis}</div><div class="analysis-grid">${trend}${targetPanel(arms)}</div>` +
    table(
      '训练分支',
      '点击分支可查看检查点、采样速度和最近的评估结果，右侧开关可单独启停各路训练。',
      ['角色 / 实验分支', '状态', '累计训练局数', '目标进度', '通关', '截断率', 'PPO 更新', '训练控制', ''],
      rows,
      arms.length
    )
  );
}
function dailyEvaluation(rows) {
  if (!rows.length) return '';
  return table(
    '结构化观测 · 日常评估',
    '标准开局，使用各角色固定的留出种子。',
    ['角色', 'PPO 更新', '评估局数', '平均楼层', '第二幕', '第三幕', '通关', '进展'],
    rows.map((r) => `<tr><td>${esc(r.name)}</td>${cnum(num(r.update))}${cnum(num(r.games))}${cnum(num(r.mean_floor, 2))}${cnum(percent(r.act2_reached, r.games))}${cnum(percent(r.act3_reached, r.games))}${cnum(num(r.wins))}<td>${r.plateau_warning ? '连续多次未提升' : '—'}</td></tr>`).join(''),
  );
}
function evaluation(groups) {
  const g = groups.find((g) => g.kind === state.evalGroup) || groups[0],
    lr = g.kind === 'lr',
    key = state.evalMetric;
  const stages = lr
    ? ['early', 'final'].filter((t) => Object.values(g.evals).some((e) => e[t]))
    : g.stages.filter((s) => Object.values(s.arms).some((a) => a.eval)).map((s) => s.index);
  if (!stages.length) return empty('这个实验组尚未发布固定种子评估。');
  const chosen = stages.find((t) => String(t) === state.stage) || stages.at(-1);
  function sample(a, stage) {
    if (lr) {
      const e = g.evals[a.id];
      return {
        stats: e?.[stage],
        before: stage === 'final' ? e?.early : null,
        attempted: e?.[stage + '_attempted'],
        ci: stage === 'final' && e?.change ? [e.change.ci95_low, e.change.ci95_high] : null,
      };
    }
    const r = g.stages.find((s) => s.index === stage)?.arms[a.id];
    return { stats: r?.eval, before: r?.before, attempted: r?.attempted, ci: r?.floor_change?.ci95 };
  }
  function trainingCountLabel(stage) {
    const counts = g.arms
      .map((a) => sample(a, stage))
      .filter((r) => r.stats && valid(r.attempted))
      .map((r) => r.attempted);
    if (!counts.length) return '训练局数待补';
    const low = Math.min(...counts), high = Math.max(...counts);
    if (low === high) return gameTick(low);
    const thousands = Math.round(low / 1000);
    if (low >= 10000 && thousands === Math.round(high / 1000)) return '约' + gameTick(thousands * 1000);
    return `${num(low)}–${num(high)} 局`;
  }
  const chosenLabel = trainingCountLabel(chosen);
  const samples = g.arms.map((a) => sample(a, chosen).stats).filter(Boolean);
  const games = sum(samples, 'games'),
    wins = sum(samples, 'wins'),
    act2 = sum(samples, 'act2');
  const floors =
    games && samples.every((s) => valid(s.mean_floor))
      ? samples.reduce((v, s) => v + s.games * s.mean_floor, 0) / games
      : null;
  const kpis =
    kpi('评估样本', 'layers', 'mint', num(games), '局', `训练进度 ${chosenLabel} · ${samples.length} 条分支`) +
    kpi('平均结束楼层', 'chart', 'blue', num(floors, 2), '层', '按各分支评估局数加权') +
    kpi('第二幕到达率', 'flag', 'purple', percent(act2, games), '', `${num(act2)} 局进入第二幕`) +
    kpi('评估通关', 'trophy', 'gold', num(wins), '局', `评估截断 ${num(sum(samples, 'truncated'))} 局`);
  const p = stages.indexOf(chosen);
  const series = g.arms.map((a, i) => ({
    id: a.id,
    name: a.name,
    color: color(a.id, i),
    points: stages.slice(0, p + 1).map((stage) => {
      const { attempted, stats } = sample(a, stage);
      return { stage, x: attempted, y: metric(stats, key) };
    }),
  }));
  const available = chartKeys.filter((k) =>
    stages.some((n) => g.arms.some((a) => valid(metric(sample(a, n).stats, k))))
  );
  const filters = select(
    'evalMetric',
    '评估趋势指标',
    available.map((k) => [k, metrics[k][0]]),
    key
  );
  const chart = chartPanel(
    '固定种子表现趋势',
    `${groupName[g.kind]} · 训练进度 ${chosenLabel} · 留出种子成绩`,
    filters,
    {
      series,
      key,
      ...gameAxis,
      family: g.kind,
    },
    true
  );
  const rows = g.arms
    .map((a, i) => {
      const { stats: s, before, attempted, ci } = sample(a, chosen);
      const diff = s && before ? s.mean_floor - before.mean_floor : null;
      const change = valid(diff) ? (diff > 0 ? '+' : '') + num(diff, 2) : '—';
      return `<tr><td>${branch(a, i)}</td>${cnum(num(attempted))}${cnum(num(s?.games))}${cnum(num(s?.mean_floor, 2))}<td class="num" title="${ci ? '配对变化 95% 置信区间 ' + ci.map((n) => num(n, 3)).join(' 至 ') : ''}">${change}</td>${cnum(percent(s?.act2, s?.games))}${cnum(percent(s?.act3, s?.games, 3))}${cnum(num(s?.wins))}${cnum(num(s?.truncated))}</tr>`;
    })
    .join('');
  let reference = '';
  if (chosen === 'final' && g.reference?.eval) {
    const r = g.reference,
      s = r.eval;
    reference = `<tr><td>历史基线 LR ${esc(r.lr)}</td>${cnum(num(r.attempted))}${cnum(num(s.games))}${cnum(num(s.mean_floor, 2))}${cnum('—')}${cnum(percent(s.act2, s.games))}${cnum(percent(s.act3, s.games, 3))}${cnum(num(s.wins))}${cnum(num(s.truncated))}</tr>`;
  }
  const comparisonNote = reference
    ? '历史基线使用相同的评估种子，顶部汇总仅计入本轮学习率分支。'
    : '楼层变化与上次固定种子评估比较，各比率以该分支的评估局数为分母。';
  return (
    `<div class="kpis">${kpis}</div>${chart}` +
    table(
      '分支评估对照',
      comparisonNote,
      [
        '实验分支',
        '累计训练局数',
        '评估局数',
        '平均楼层',
        '楼层变化',
        '第二幕到达率',
        '第三幕到达率',
        '通关',
        '截断',
      ],
      rows + reference,
      null,
      select(
        'stage',
        '按累计训练局数选择评估',
        stages.toReversed().map((s, i) => [i === 0 ? 'latest' : String(s), trainingCountLabel(s)]),
        chosen === stages.at(-1) ? 'latest' : chosen
      )
    )
  );
}
function diagnostics() {
  const families = diagnostic?.families || [],
    f = families.find((f) => f.id === state.family) || families[0];
  if (!f) return empty('尚未找到含更新次数的 PPO 训练日志。');
  const available = Object.keys(metrics).filter(
    (k) => !chartKeys.includes(k) && f.series.some((s) => s.data.some((row) => valid(row[k])))
  );
  if (!available.length) return empty('日志尚未记录可绘制的 PPO 指标。');
  const key = available.includes(state.diagMetric) ? state.diagMetric : available[0];
  const series = f.series.map((s, i) => ({
    id: s.id,
    name: s.name,
    color: colors[i],
    points: s.data.map((r) => ({ x: r.update, y: metric(r, key) })),
  }));
  const filter = select(
    'diagMetric',
    'PPO 诊断指标',
    available.map((k) => [k, metrics[k][0]]),
    key
  );
  const rows = f.series
    .map((s, i) => {
      const r = s.data.at(-1),
        stops = s.data.filter((r) => valid(r.early_stop));
      return `<tr><td><span class="branch"><i class="dot" style="background:${colors[i]}"></i>${esc(s.name)}</span></td>${cnum(num(r.update))}${cnum(val(r.lr, 'lr'))}${cnum(val(r.approx_kl, 'approx_kl'))}${cnum(val(metric(r, 'clip_fraction'), 'clip_fraction'))}${cnum(val(r.vf_loss, 'vf_loss'))}${cnum(val(r.normalized_entropy, 'normalized_entropy'))}${cnum(stops.length ? num(stops.filter((r) => r.early_stop > 0).length) : '—')}</tr>`;
    })
    .join('');
  const sub =
    f.id === 'lr'
      ? '各学习率分支的等步数训练阶段，横轴为检查点的 PPO 更新次数。'
      : '按日志内的 PPO 更新次数展示各角色记录。';
  return (
    chartPanel('优化器指标趋势', sub, filter, { series, key, xLabel: 'PPO 更新', family: f.id }, true) +
    table(
      '优化器读数',
      '各分支最近一次有记录的更新；提前停止为所选日志内的累计次数。',
      ['实验分支', '更新次数', '学习率', '近似 KL', '裁剪比例', '价值损失', '归一化熵', '提前停止'],
      rows,
      f.series.length
    )
  );
}
function currentArm(id) {
  return (data?.groups || []).flatMap((g) => g.arms).find((a) => a.group + '/' + a.id === id);
}
function facts(items) {
  return `<div class="facts">${items.map(([k, v]) => `<div><span>${esc(k)}</span><strong>${esc(v)}</strong></div>`).join('')}</div>`;
}
function showDialog(title, body) {
  $('#dialog-title').textContent = title;
  $('#dialog-body').innerHTML = body;
  if (!$('#detail').open) $('#detail').showModal();
}
function showArm(id) {
  const a = currentArm(id);
  if (!a) return;
  dialogArm = id;
  const g = data.groups.find((g) => g.kind === a.group);
  const record = [...g.stages].reverse().find((s) => s.arms[a.id]?.eval)?.arms[a.id];
  const experiment = g.evals[a.id];
  const evaluationKey = experiment?.final ? 'final' : 'early';
  const latest = experiment?.[evaluationKey] || record?.eval;
  const evaluatedAt = experiment?.[evaluationKey] ? experiment[evaluationKey + '_attempted'] : record?.attempted;
  const speed = a.phase === 'training' ? num(a.steps_s) : '—';
  let body =
    `<p class="detail-note">${esc(groupName[a.group])} · ${esc(a.reward || '奖励方案未记录')}　${badge(a.phase)}</p>` +
    facts([
      ['累计训练 / 目标局数', num(a.attempted) + ' / ' + num(a.target)],
      ['目标完成率', percent(a.attempted, a.target)],
      ['正常终局', num(a.completed)],
      ['截断局数', num(a.truncated)],
      ['训练通关', num(a.wins)],
      ['训练通关率', percent(a.wins, a.attempted, 5)],
      ['累计决策步数', num(a.decisions)],
      ['累计 PPO 更新', num(a.end_updates)],
      ['模型保存时的训练局数', num(a.saved_attempted)],
      ['近期采样（步/秒）', speed],
      ['近期训练（局/分钟）', a.phase === 'training' ? num(a.games_min, 1) : '—'],
      ...(a.phase === 'training' && a.games_min > 0 && a.target
        ? [
            [
              '按近期速度预计剩余',
              num(Math.ceil(Math.max(0, a.target - a.attempted) / a.games_min)) + ' 分钟',
            ],
          ]
        : []),
      ...(a.fixed_discard_adjustment_limit ? [['弃牌调整上限', num(a.fixed_discard_adjustment_limit)]] : []),
    ]);
  if (latest)
    body +=
      `<h3>最近固定种子评估${valid(evaluatedAt) ? ' · 训练到 ' + num(evaluatedAt) + ' 局' : ''}</h3>` +
      facts([
        ['评估局数', num(latest.games)],
        ['平均结束楼层', num(latest.mean_floor, 2)],
        ['第二幕到达率', percent(latest.act2, latest.games)],
        ['第三幕到达率', percent(latest.act3, latest.games, 3)],
        ['通关', num(latest.wins)],
        ['截断', num(latest.truncated)],
      ]);
  body += `<p class="detail-note">分支最后心跳　${esc(date(a.heartbeat_at))}</p>`;
  if (a.checkpoint) body += `<h3>已保存的模型</h3><p class="source-line">${esc(a.checkpoint)}</p>`;
  if (a.error) body += `<div class="notice">${esc(a.error)}</div>`;
  showDialog(a.name, body);
}
function searchTraining(run) {
  const { settings: cfg, arms } = run;
  if (!arms.length) return empty('等待六路训练创建报告。');
  const total = (group, key) => arms.reduce((n, a) => n + (a[group]?.[key] ?? 0), 0);
  const games = total('counts', 'games'), goal = cfg.target * arms.length;
  const kpis =
    kpi('累计训练局数', 'layers', 'mint', num(games), '局', `目标 ${num(goal)} 局 · 已完成 ${percent(games, goal)}`) +
    kpi('前瞻搜索', 'steps', 'blue', num(total('search', 'searched_decisions')), '次',
        `每次最多 ${cfg.candidates} 个候选动作 · 向前模拟 ${cfg.lookahead_steps} 步`) +
    kpi('价值头评分', 'target', 'gold', num(total('search', 'critic_leaves')), '次',
        `搜索叶节点评分 · 价值权重 ${num(cfg.value_weight, 2)}`) +
    kpi('搜索蒸馏样本', 'check', 'purple', num(total('counts', 'distill_examples')), '条',
        `已执行 ${num(total('counts', 'distill_updates'))} 次蒸馏更新`);
  const key = state.searchMetric;
  const series = arms.map((a) => {
    const windows = [...a.history];
    if (a.window?.games) windows.push({ ...a.window, attempted: a.counts.games });
    return {
      id: a.id, name: a.name, color: color(a.id),
      points: windows.map((r, index) => ({ stage: r.attempted, x: r.attempted, pinKey: index, sample: r.games,
        y: key === 'mean_floor' ? r.floors / r.games : metric(r, key) })),
    };
  });
  const trend = chartPanel('新模型训练表现',
    `每约 ${num(cfg.report_games)} 局汇总一次。末点随当前这批已结束的对局更新。`,
    select('searchMetric', '训练曲线指标', ['mean_floor', 'act2', 'act3', 'truncated', 'win_rate'].map((k) => [k, metrics[k][0]]), key),
    { family: 'search', key, series, ...gameAxis }, true);
  const name = (a) => `<td><span class="branch"><i class="dot" style="background:${color(a.id)}"></i>${esc(a.name)}</span></td>`;
  const training = table('六路训练进度', `每路从新权重训练 ${num(cfg.target)} 局。局数包括正常结束和截断的对局。`,
    ['角色 / 分支', '状态', '累计训练局数', '目标进度', '平均楼层', '第二幕到达率', '通关', '截断', 'PPO 更新', '更新设备', '本次启动均速（步/秒）'],
    arms.map((a) => {
      const c = a.counts || {}, g = c.games || 0;
      const pct = Math.min(100, 100 * g / cfg.target);
      return `<tr>${name(a)}<td title="${esc(a.error || '')}">${badge(a.phase)}</td>${cnum(num(g))}
        <td><span class="progress-cell"><span class="track"><span style="width:${pct}%"></span></span>${num(pct, 2)}%</span></td>
        ${cnum(g ? num(c.floors / g, 2) : '—')}${cnum(percent(c.act2, g))}${cnum(num(c.wins))}${cnum(num(c.truncated))}
        ${cnum(num(a.updates))}<td>${esc((a.device || cfg.device || 'cpu').toUpperCase())}</td>
        ${cnum(a.phase === 'training' ? num(a.steps_s) : '—')}</tr>`;
    }).join(''));
  const timings = table('六路训练耗时',
    '显示最近一次更新的墙钟耗时。采样包含搜索。保存和评估分别显示最近一次记录。',
    ['角色 / 分支', '版本', '同步（毫秒）', '采样（毫秒）', '其中搜索（毫秒）', 'PPO（毫秒）', '蒸馏（毫秒）', '保存（毫秒）', '评估（秒）', '评估跳过步数'],
    arms.map((a) => {
      const ms = ['sync', 'rollout', 'search', 'ppo', 'distill', 'checkpoint'].map((k) => num(a.timings_ms?.[k], 1));
      return `<tr>${name(a)}${[num(a.training_revision), ...ms, num(a.evaluation?.seconds, 2), num(a.evaluation?.skipped_slots)].map(cnum).join('')}</tr>`;
    }).join(''));
  const teacher = arms.some((a) => valid(a.teacher_batch_size)) ? table('搜索教师调度',
    `每 ${num(cfg.teacher_interval)} 个采样步增加 1 次预算，凑齐一组后轮选当前可用的战斗局面。组数、预算和尝试次数从第五版开始累计。简单局面也计入尝试，但不一定触发前瞻搜索。`,
    ['角色 / 分支', '原生 CPU 特征', '每组目标局面数', '已尝试组数', '搜索预算（次）', '实际尝试（次）', '预算使用率'],
    arms.map((a) => {
      const s = a.search || {};
      const native = a.native_features === true ? '开启' : a.native_features === false ? '关闭' : '—';
      const budget = s.teacher_budget;
      const attempts = valid(budget) ? s.teacher_attempts ?? 0 : null;
      const batches = valid(budget) ? s.teacher_batches ?? 0 : null;
      return `<tr>${name(a)}${[native, num(a.teacher_batch_size), num(batches), num(budget), num(attempts),
        percent(attempts, budget)].map(cnum).join('')}</tr>`;
    }).join('')) : '';
  const breakdown = table('按开局类型统计第二幕到达率',
    '按已结束的训练对局统计，包含探索和搜索教师介入。固定种子评估使用标准开局和独立决策。',
    ['角色 / 分支', '标准开局', '加牌开局', '精简开局', '已保存局数', '待保存局数', '历史回滚局数'],
    arms.map((a) => {
      const rates = ['standard', 'extra', 'thin'].map((kind) => {
        const group = a.openings?.[kind];
        return group?.games ? percent(group.act2, group.games) + ' / ' + num(group.games) + ' 局' : '—';
      });
      const pending = valid(a.saved) && valid(a.counts?.games) ? a.counts.games - a.saved : null;
      return `<tr>${name(a)}${rates.map(cnum).join('')}${cnum(num(a.saved))}${cnum(num(pending))}${cnum(num(a.counts?.rolled_back_episodes))}</tr>`;
    }).join(''));
  const details = table('课程开局与搜索',
    `标准开局概率 ${num(100 * (1 - cfg.start_share - cfg.thin_share))}%，加牌 ${num(100 * cfg.start_share)}%，精简牌组 ${num(100 * cfg.thin_share)}%。搜索决策、价值头评分和蒸馏样本按实验全程累计。`,
    ['角色 / 分支', '已记录开局种子', '已记录终局', '加牌开局¹', '精简开局¹', '搜索决策', '价值头评分', '蒸馏样本', '最近蒸馏损失', '最近终局种子'],
    arms.map((a) => {
      const c = a.counts || {}, s = a.search || {};
      const numbers = [c.seed_starts, c.seed_endings ?? c.games, c.extra_cards, c.thin, s.searched_decisions, s.critic_leaves, c.distill_examples];
      return `<tr>${name(a)}${numbers.map((n) => cnum(num(n ?? 0))).join('')}${cnum(num(a.diagnostics?.distill_loss, 4))}${cnum(esc(a.last_seed || '—'))}</tr>`;
    }).join(''));
  const fixed = table('固定种子评估',
    `首批约 ${num(cfg.report_games)} 局后评估，此后每 ${num(cfg.eval_interval)} 局和训练结束时，用相同的 ${num(cfg.eval_games)} 个标准开局检验策略。`,
    ['角色 / 分支', '评估时训练局数', '评估样本', '平均楼层', '第二幕到达率', '第三幕到达率', '通关', '截断'],
    arms.map((a) => {
      const e = a.evaluation;
      return `<tr>${name(a)}${e ? [num(e.attempted), num(e.games), num(e.mean_floor, 2), percent(e.act2_reached, e.games),
        percent(e.act3, e.games), num(e.wins), num(e.truncated)].map(cnum).join('') : '<td colspan="7" class="mini">等待首次评估</td>'}</tr>`;
    }).join(''));
  return `<div class="kpis">${kpis}</div>${trend}<div class="search-tables">${training}${timings}${teacher}${breakdown}${details}
    <p class="seed-note">¹ 开局类型按已结束的对局统计。原始终局记录包含历史回滚的对局，累计训练局数已排除这些记录。开局种子也包含未完成的对局。</p>${fixed}</div>`;
}
function showSources() {
  dialogArm = null;
  if (state.page === 'search') {
    showDialog('新模型训练数据源', '<p class="detail-note">每个分支单独保存训练权重和逐局种子。每次续训新建一个记录目录。</p>' +
      '<h3>逐局训练种子</h3><p class="source-line">reports/search_training_v2/分支/sessions/批次/starts/</p>' +
      '<h3>逐局结果与种子</h3><p class="source-line">reports/search_training_v2/分支/sessions/批次/episodes/</p>' +
      '<h3>固定评估种子与逐局结果</h3><p class="source-line">各分支目录下的 evaluation_seeds.json 和 evaluations/</p>');
    return;
  }
  const groups = data?.groups || [];
  let body =
    '<p class="detail-note">总览汇总最近一轮主训练和学习率实验的局数。训练趋势按累计训练局数展示各段已核对的成绩。</p>';
  for (const g of groups)
    body += `<h3>${esc(groupName[g.kind])}</h3><p class="source-line">${esc(g.source)}/summary.json</p>`;
  if (state.page === 'diagnostics')
    for (const s of (diagnostic?.families.find((f) => f.id === state.family) || diagnostic?.families[0])
      ?.series || [])
      body += `<h3>${esc(s.name)}</h3><p class="source-line">${esc(s.source)}</p>`;
  showDialog('本地数据源', body);
}
function render() {
  const page = state.page,
    groups = data?.groups || [];
  const selected = groups.filter((g) => state.scope === 'all' || g.kind === state.scope);
  const scope = selected.length ? selected : groups;
  const arms = scope.flatMap((g) => g.arms);
  chartSpec = null;
  $('#heading').textContent = $('#crumb').textContent = pages[page];
  document.title = pages[page] + ' · SpireRL';
  document.querySelectorAll('nav [data-page]').forEach((b) => {
    b.classList.toggle('active', b.dataset.page === page);
    if (b.dataset.page === page) b.setAttribute('aria-current', 'page');
    else b.removeAttribute('aria-current');
  });
  let html = '',
    controls = '',
    subtitle = '';
  if (page === 'overview') {
    const active = arms.filter((a) => a.phase === 'training' || a.phase === 'launching').length;
    const stale = arms.filter((a) => a.phase === 'stale').length;
    subtitle = `<span class="subline"><i class="dot" style="background:${active ? '#448764' : '#9ba49a'}"></i>${active ? '训练进行中' : stale ? '心跳超时' : '当前无活跃训练'}<b>·</b>${new Set(arms.map((a) => a.role)).size} 个角色<b>·</b>${arms.length} 条实验分支</span>`;
    if (groups.length)
      controls = select(
        'scope',
        '总览实验范围',
        [['all', '全部实验'], ...groups.map((g) => [g.kind, groupName[g.kind]])],
        state.scope,
        'filter'
      );
    html = scope.length
      ? overview(scope)
      : empty(data ? '尚未找到主训练或学习率实验报告。训练生成报告后会自动显示。' : '正在读取本机训练报告…');
  } else if (page === 'search') {
    subtitle = searchRun?.arms.length ? `${esc(searchRun.settings.encoder)} 注意力模型 · 六路独立权重 · 每路 ${esc(gameTick(searchRun.settings.target))}` : '正在读取新模型训练报告…';
    html = searchRun ? searchTraining(searchRun) : empty('正在读取新模型训练报告…');
    if (searchRun?.arms.length && searchRun.arms.some((a) => a.phase !== 'complete')) {
      const stopping = searchRun.running && searchRun.stop_requested;
      controls = `<button class="search-control" id="search-control" ${stopping || searchControlBusy ? 'disabled' : ''}>${stopping ? '正在保存模型…' : searchRun.running ? '暂停六路训练' : '继续六路训练'}</button>`;
    }
  } else if (page === 'evaluation') {
    subtitle = '同一分支的检查点使用固定留出种子，便于比较楼层、幕数和通关表现。';
    if (groups.length)
      controls = select(
        'evalGroup',
        '评估实验组',
        groups.map((g) => [g.kind, groupName[g.kind]]),
        state.evalGroup,
        'filter'
      );
    const daily = dailyEvaluation(data?.daily_evaluations || []);
    html = daily + (groups.length ? evaluation(groups) : daily ? '' : empty('尚未找到可评估的训练分支。'));
  } else {
    subtitle = '查看各次策略更新的损失、裁剪比例、策略熵与学习率。';
    const families = diagnostic?.families || [];
    if (families.length)
      controls = select(
        'family',
        '诊断数据源',
        families.map((f) => [f.id, f.name]),
        state.family,
        'filter'
      );
    html = diagnostic ? diagnostics() : empty('正在读取 PPO 训练日志…');
  }
  $('#subtitle').innerHTML = subtitle;
  $('#page-actions').innerHTML = controls;
  $('#content').innerHTML = html;
  $('#content').setAttribute('aria-busy', String(page === 'search' ? !searchRun : !data));
  const audits = (page === 'search' ? [] : groups)
    .filter((g) => g.audit_error)
    .map((g) => groupName[g.kind] + '核对异常：' + g.audit_error);
  $('#notice').innerHTML = [errorText, ...audits]
    .filter(Boolean)
    .map((msg) => `<div class="notice">${esc(msg)}</div>`)
    .join('');
  const updated = page === 'search' ? searchRun : data;
  if (updated) $('#updated').textContent = '看板读取于 ' + date(updated.time);
  paintIcons();
  drawChart();
  for (const k of ['scope', 'trend', 'metric', 'evalGroup', 'evalMetric', 'stage', 'family', 'diagMetric', 'searchMetric']) {
    const el = document.getElementById(k);
    if (el)
      el.onchange = () => {
        state[k] = el.value;
        if (k === 'evalGroup') state.stage = 'latest';
        render();
        document.getElementById(k)?.focus();
      };
  }
  document.querySelectorAll('[data-arm]').forEach((b) => (b.onclick = () => showArm(b.dataset.arm)));
  if ($('#search-control')) $('#search-control').onclick = async () => {
    if (searchControlBusy) return;
    searchControlBusy = true;
    render();
    try {
      const r = await fetch('/api/search-training', { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action: searchRun.running ? 'stop' : 'start' }) });
      if (!r.ok) throw Error((await r.json()).error || r.status);
      await refresh();
    } catch (e) {
      errorText = '训练控制失败：' + e.message;
    } finally {
      searchControlBusy = false;
      render();
    }
  };
  document
    .querySelectorAll('[data-train]')
    .forEach((b) => (b.onclick = () => toggleTraining(b.dataset.train, b.dataset.next === 'start')));
  if (dialogArm && $('#detail').open) showArm(dialogArm);
}
async function toggleTraining(id, start) {
  const a = currentArm(id);
  if (!a || !a.can_train || pendingArms.has(id)) return;
  const slash = id.indexOf('/');
  const group = id.slice(0, slash);
  const arm = id.slice(slash + 1);
  pendingArms.add(id);
  render();
  try {
    const reply = await fetch('/api/training', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ group, arm, action: start ? 'start' : 'stop' }),
    });
    const payload = await reply.json().catch(() => ({}));
    if (!reply.ok || payload.ok === false) {
      throw new Error(payload.error || `请求失败 (${reply.status})`);
    }
    errorText = '';
    await refresh();
    if (start) {
      clearTimeout(followUpTimer);
      followUpTimer = setTimeout(() => {
        if (!$('#refresh').disabled) refresh();
      }, 1500);
    }
  } catch (e) {
    errorText = `${a.name} ${start ? '开启' : '停止'}训练失败：${e.message || e}`;
  } finally {
    pendingArms.delete(id);
    render();
  }
}
async function refresh() {
  const req = ++requestId;
  $('#refresh').disabled = true;
  const get = async (path) => {
    const r = await fetch(path, { cache: 'no-store' });
    if (!r.ok) throw Error(r.status);
    return r.json();
  };
  try {
    const [snap, diag, search] = await Promise.all([
      state.page === 'search' ? Promise.resolve(null) : get('/api/snapshot'),
      state.page === 'diagnostics' ? get('/api/diagnostics') : Promise.resolve(null),
      state.page === 'search' ? get('/api/search-training') : Promise.resolve(null),
    ]);
    if (req !== requestId) return;
    if (snap) data = snap;
    if (diag) diagnostic = diag;
    if (search) searchRun = search;
    errorText = '';
  } catch (e) {
    if (req !== requestId) return;
    if (state.page === 'search' && e.message === '404' && location.hostname === '127.0.0.1' && location.port === '8765') {
      location.replace('http://127.0.0.1:8766/#search');
      return;
    }
    errorText = '读取失败，请检查本地看板服务。' + (data ? ' 当前保留上次成功读取的数据。' : '');
  }
  if (req === requestId) {
    $('#refresh').disabled = false;
    render();
  }
}
function navigate() {
  state.page = hashPage();
  render();
  refresh();
}
document.querySelectorAll('[data-page]').forEach((b) => {
  b.onclick = () => {
    location.hash = b.dataset.page;
  };
});
window.addEventListener('hashchange', navigate);
$('#sources').onclick = showSources;
$('#close').onclick = () => $('#detail').close();
$('#detail').addEventListener('close', () => {
  dialogArm = null;
});
$('#detail').onclick = (e) => {
  if (e.target === $('#detail')) {
    const r = $('#detail').getBoundingClientRect();
    if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom)
      $('#detail').close();
  }
};
$('#auto').onclick = () => {
  state.auto = !state.auto;
  $('#auto').setAttribute('aria-checked', String(state.auto));
  if (state.auto) refresh();
};
$('#refresh').onclick = refresh;
setInterval(() => {
  if (state.auto && !document.hidden && !$('#refresh').disabled) refresh();
}, 10000);
window.addEventListener('resize', () => {
  clearTimeout(timer);
  timer = setTimeout(drawChart, 100);
});
paintIcons();
render();
refresh();
