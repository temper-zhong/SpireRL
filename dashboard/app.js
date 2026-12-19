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
const pages = { overview: '训练总览', v6: 'V6 训练', v5: 'V5 训练', v4: 'V4 训练', search: 'V2 / V3 训练', evaluation: '固定种子评估', diagnostics: 'PPO 诊断' };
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
  queued: '等待轮训',
  recovering: '恢复中',
  quarantined: '恢复失败，已停用',
  waiting_for_memory: '等待显存',
  waiting_for_release: '等待资源释放',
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
  eye: '<path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7-10-7-10-7Z"/><circle cx="12" cy="12" r="3.4"/>',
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
  v4Metric: 'mean_floor',
  v4Mode: 'training',
  v6Id: '',
  family: 'lr',
  diagMetric: 'approx_kl',
  auto: true,
};
let data = null,
  v6Data = null,
  v6Busy = false,
  rotationRuns = {v4:null, v5:null},
  rotationBusy = false,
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
function transformerTraining(v3) {
  if (!v3?.lanes.length) return '';
  const active = v3.lanes.filter((a) => a.phase === 'training' && valid(a.steps_s));
  const total = active.reduce((sum, a) => sum + a.steps_s, 0);
  const speed = active.length ? `${num(total)} 步/秒` : null;
  const summary = table('V3 · 观者与故障机器人',
    `每路目标 ${num(v3.target)} 局，含最初各 ${num(v3.shared_games)} 局共享训练。按已结束的对局统计，含搜索辅助。页面上的 V2 按钮只控制旧实验。`,
    ['角色', '状态', '已完成', '目标进度', '已保存', '平均楼层', '到达第二幕', '通关', '截断', '蒸馏样本', '辅助损失', '步/秒'],
    v3.lanes.map((a) => {
      const c = a.counts || {}, g = c.games || 0;
      const pct = Math.min(100, 100 * g / v3.target);
      return `<tr><td>${esc(a.name)}</td><td title="${esc(a.error || '')}">${badge(a.phase)}</td>${cnum(num(g))}
        <td><span class="progress-cell"><span class="track"><span style="width:${pct}%"></span></span>${num(pct, 2)}%</span></td>
        ${[num(a.saved), g ? num(c.floors / g, 2) : '—', percent(c.act2, g), num(c.wins), num(c.truncated),
           num(c.distill_examples), num(a.diagnostics?.aux_loss, 4), a.phase === 'training' ? num(a.steps_s) : '—'].map(cnum).join('')}</tr>`;
    }).join(''), speed);
  if (!v3.lanes.some((a) => a.learner)) return summary;
  const performance = table('V3 采样与更新',
    '最近一批耗时，单位为毫秒。采样含搜索，采样与学习的时间有重叠。策略落后表示采样时的模型比学习器少更新了几次。',
    ['角色', '精度', '小批量 × 轮数', '策略落后', '采样', '其中搜索', '等待采样', 'PPO', '辅助回填', '蒸馏', 'CUDA Graph 更新占比'],
    v3.lanes.map((a) => {
      const m = a.timings_ms || {}, d = a.diagnostics || {}, l = a.learner;
      const cells = [l ? (l.bf16 ? 'BF16' : 'FP32') : '—', l ? `${num(l.batch_size)} × ${num(l.epochs)}` : '—',
        num(d.policy_lag), ...['rollout', 'search', 'wait', 'ppo', 'delayed', 'distill'].map((k) => num(m[k])),
        percent(d.graph_batches, d.optimizer_steps, 0)];
      return `<tr><td>${esc(a.name)}</td>${cells.map(cnum).join('')}</tr>`;
    }).join(''));
  return `<div class="search-tables">${summary}${performance}</div>`;
}
function searchTraining(run) {
  const { settings: cfg, arms } = run;
  const v3 = transformerTraining(run.v3);
  if (!arms.length) return v3 || empty('等待训练创建报告。');
  const total = (group, key) => arms.reduce((n, a) => n + (a[group]?.[key] ?? 0), 0);
  const games = total('counts', 'games'), goal = cfg.target * arms.length;
  const kpis =
    kpi('V2 累计训练局数', 'layers', 'mint', num(games), '局', `目标 ${num(goal)} 局 · 已完成 ${percent(games, goal)}`) +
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
  const trend = chartPanel('V2 训练表现',
    `每约 ${num(cfg.report_games)} 局汇总一次。末点随当前这批已结束的对局更新。`,
    select('searchMetric', '训练曲线指标', ['mean_floor', 'act2', 'act3', 'truncated', 'win_rate'].map((k) => [k, metrics[k][0]]), key),
    { family: 'search', key, series, ...gameAxis }, true);
  const name = (a) => `<td><span class="branch"><i class="dot" style="background:${color(a.id)}"></i>${esc(a.name)}</span></td>`;
  const training = table('V2 六路训练进度', `每路从新权重训练 ${num(cfg.target)} 局。局数包括正常结束和截断的对局。`,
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
  return `${v3}<div class="kpis">${kpis}</div>${trend}<div class="search-tables">${training}${timings}${teacher}${breakdown}${details}
    <p class="seed-note">¹ 开局类型按已结束的对局统计。原始终局记录包含历史回滚的对局，累计训练局数已排除这些记录。开局种子也包含未完成的对局。</p>${fixed}</div>`;
}
function renderRotation(run, version) {
  const v5 = version === 'v5';
  const rotation = run.rotation || {};
  const current = run.lanes.find(a => a.active && a.learner?.turn_end);
  const lanes = run.lanes.map(a => !run.rotation && current && !a.active && a.phase === 'starting' ?
    { ...a, phase:'queued' } : a);
  const key = state.v4Metric, evalMode = state.v4Mode === 'evaluation';
  const owner = current || lanes.find(a => a.character === rotation.role);
  const verifyAt = owner?.learner?.verify_at;
  const probe = rotation.probe_required || 100;
  const testing = run.running && (rotation.phase === 'validating' ||
    (!run.rotation && verifyAt && owner.updates < verifyAt));
  const verifiedCount = rotation.consecutive ?? (probe + owner?.updates - verifyAt);
  const turnEnd = rotation.turn_end ?? owner?.learner?.turn_end;
  const stateText = run.stop_requested ? (run.running ? '正在保存进度' : '轮训已暂停') :
    !run.running ? (lanes.every(a => a.phase === 'complete') ? '训练已完成' : '未运行') :
    testing ? '单路稳定性验证' : '单角色轮训';
  const heading = testing ? `${num(verifiedCount)} / ${num(probe)} 次连续更新` :
    `每轮 ${num(rotation.turn_games || 2000)} 局`;
  const rotationInfo = `<section class="panel v4-rotation" aria-label="当前轮训">
    <div><strong>${esc(stateText)}</strong><span>${heading}</span></div>
    ${run.running && owner ? `<div><strong>${esc(owner.name)}</strong><span>本轮目标累计 ${num(turnEnd)} 局</span></div>` : ''}
    ${run.running && valid(rotation.free_mib) ? `<div><strong>剩余显存 ${num(rotation.free_mib/1024,2)} GiB</strong>
    <span>本轮采样最低 ${num(rotation.min_free_mib/1024,2)} GiB</span></div>` : ''}
    <div><strong>超时保护</strong><span>5 分钟告警 · 10 分钟恢复</span></div>
  </section>`;
  const tone = (a) => a.character === 'WATCHER' ? '#80649c' : '#357790';
  const name = (a) => `<span class="branch"><i class="dot" style="background:${tone(a)}"></i>${esc(a.name)}</span>`;
  const stats = (values) => values.map(([label, value]) =>
    `<div><dt>${label}</dt><dd>${value}</dd></div>`).join('');
  const alerts = lanes.map(a => {
    if (a.phase === 'stale') return a.name + ' 已连续 5 分钟没有新更新，达到 10 分钟将尝试恢复。';
    if (a.phase === 'recovering') return a.name + ' 正在从最近保存的检查点恢复。';
    if (a.phase === 'quarantined') return a.name + ' 连续 3 次恢复失败，已停用。诊断记录在 reports/search_training_' + version + '/diagnostics/。';
    if (a.phase === 'waiting_for_memory') return '可用显存低于 1.5 GiB，启动已延后。';
    return a.error && a.name + ' · ' + a.error;
  });
  if (current && rotation.free_mib < rotation.reserve_mib)
    alerts.push('可用显存低于 1.5 GiB，请关注后续更新是否正常。');
  const errors = [run.error, ...alerts]
    .filter(Boolean).map(x => `<div class="notice">${esc(x)}</div>`).join('');
  const cards = lanes.map(a => {
    const c = a.counts || {}, n = c.games || 0, progress = Math.min(100, 100 * n / run.target);
    const active = a.phase === 'training', rate = a.games_s;
    const remain = (a.learner?.turn_end ?? run.target) - n;
    const minutes = active && n >= 100 && rate > 0 ? Math.max(0, remain) / rate / 60 : null;
    const eta = valid(minutes) ? `本轮约余 ${num(minutes, 1)} 分钟` : '';
    const focus = a.character === 'DEFECT' ? '第二幕' : '第一幕首领';
    const practiceNote = v5 ? `<div class="v5-practice">
      <span>${focus}专项 · 练习 ${num(c.practice_focused ?? 0)} 场</span>
      <span>${active && rate > 0 ? num(rate*60,1)+' 局/分钟' : '累计示范 '+num(c.practice_examples ?? 0)+' 条'}</span>
    </div>` : '';
    return `<article class="panel v4-role" style="--tone:${tone(a)}">
      <div class="v4-top"><h2>${name(a)}</h2>${badge(a.phase)}
      <small>${active ? num(a.steps_s) + ' 步/秒' : a.phase === 'evaluating' ? '固定种子评估' : ''}</small></div>
      <div class="v4-meter"><strong>${num(n)}</strong><span>/ ${num(run.target)} 局</span>
        <b>${num(progress, 2)}%</b></div>
      <progress value="${progress}" max="100" aria-label="${esc(a.name)}训练进度"></progress>
      <div class="v4-saved"><span>已保存 ${num(a.saved)} 局</span><span>${eta}</span></div>
      <dl>${stats([['平均楼层', n ? num(c.floors/n, 2) : '—'], ['第二幕', percent(c.act2,n)],
                    ['第三幕', percent(c.act3,n)], ['通关', num(c.wins ?? 0) + ' 局']])}</dl>${practiceNote}
    </article>`;
  }).join('');
  const series = lanes.map(a => {
    const points = evalMode ? (a.evaluations || []).map(r => ({ ...r, act2:r.act2_reached, act3:r.act3_reached })) : [...(a.history || [])];
    if (!evalMode && a.window?.games) points.push({ ...a.window, attempted:a.counts.games });
    return { id:a.character, name:a.name, color:tone(a), points:points.map((r, i) => ({
      stage:r.attempted, x:r.attempted, pinKey:i, sample:r.games,
      y:key === 'mean_floor' && !evalMode ? r.floors/r.games : metric(r,key),
    })) };
  });
  const chart = chartPanel(evalMode ? '独立评估趋势' : '训练趋势',
    evalMode ? '关闭搜索，使用固定种子和最高分合法动作。第 0 局为含初始策略偏好的未训练模型。' :
    `包含搜索辅助，每约 ${num(run.window_games)} 局汇总一次。最后一点随当前批次更新。`,
    select('v4Mode', '数据来源', [['training','训练对局'],['evaluation','固定种子']], state.v4Mode) +
    select('v4Metric', version.toUpperCase() + ' 趋势指标', ['mean_floor','act2','act3','win_rate','truncated'].map(k => [k,metrics[k][0]]),key),
    { family:version + '-' + state.v4Mode, key, series, ...gameAxis }, true);
  const rows = build => lanes.map(a =>
    `<tr><td>${name(a)}</td>${build(a, a.counts || {}).map(cnum).join('')}</tr>`).join('');
  const evaluation = table('固定种子评估',
    `每路先记录零局起点，训练约 64 局后复测，此后每约 ${num(run.eval_interval)} 局复测。评估不计入训练。`,
    ['角色','训练局数','评估局数','起点楼层','最新楼层','较起点','进入第二幕','进入第三幕','通关','截断'],
    rows(a => {
      const first = a.evaluations?.[0], r = a.evaluations?.at(-1);
      const delta = r?.mean_floor - first?.mean_floor;
      return [num(r?.attempted),num(r?.games),num(first?.mean_floor,2),num(r?.mean_floor,2),
        r?.attempted ? (delta > 0 ? '+' : '') + num(delta,2) : '—',percent(r?.act2_reached,r?.games),
        percent(r?.act3_reached,r?.games),num(r?.wins),num(r?.truncated)];
    }));
  const behavior = table('决策行为',
    '训练累计次数。提前结束的两列可以重叠，分别统计还能打出基础打击、仍受伤且能出基础防御的回合。',
    ['角色','结束回合','可打击时结束','可防御时结束','用药','丢药','拿牌','跳过','预见操作','取消预见'],
    rows((a,c) => ['end','end_strike','end_defend','use','discard','take','skip','scry','unpick'].map(k => num(c[k]))));
  const coach = table('搜索与战外示范',
    '搜索覆盖率按实际进入前瞻搜索的决策占比计算。战外示范只参与学习，不替换实战动作。',
    ['角色','总决策','战斗搜索','搜索覆盖率','改变首选动作','战外示范','奖励','路线','商店','营火','卡牌处理'],
    rows((a,c) => [num(c.decisions),num(c.search_examples),percent(c.search_examples,c.decisions),
      num(c.search_changes),num(c.strategy_examples),...['rewards','map','shop','rest','card_select'].map(k => num(c['guide_'+k] ?? 0))]));
  const updates = table('学习器与辅助目标',
    '前进目标统计已知结果的决策数。第二幕、第三幕和通关目标按真实成功局数逐步增加权重。',
    ['角色','PPO 批次','批量 × 轮数','上批更新','上批 KL 峰值','辅助损失','前进 1 层','前进 3 层','前进 6 层','二幕 / 三幕 / 通关权重'],
    rows(a => [num(a.updates),a.learner ? `${num(a.learner.batch_size)} × ${num(a.learner.epochs)}` : '—',
      num(a.diagnostics?.optimizer_steps),num(a.diagnostics?.peak_choice_kl,4),num(a.diagnostics?.aux_loss,4),
      ...[1,3,6].map(i => num(a.targets?.['advance_'+i])),[1,2,0].map(i => num(a.aux_weights?.[i],3)).join(' / ')]));
  const practice = v5 ? table('失败房间练习',
    '从本角色的训练败局恢复战斗，比较其他出牌。练习和固定评估均不计入每个角色的 50,000 局标准开局。',
    ['角色','优先练习','练习场次','命中优先房间','示范动作','改变首选','重放步数','搜索步数'],
    rows((a,c) => [a.character === 'DEFECT' ? '第二幕' : '第一幕首领',
      ...['fights','focused','examples','changes','replay_steps','search_steps'].map(k => num(c['practice_'+k] ?? 0))])) : '';
  const local = v5 ? table('一代专项学习',
    '显示已有结算依据的训练样本数。尚未得到结果的决策会等到后续批次再学习。',
    ['角色','专项特征','本回合保血','本回合取胜','下一战取胜','到达本幕首领'],
    rows(a => [a.character === 'DEFECT' ? '集中与充能球' : '姿态与退怒',
      ...['turn_safe','finish_turn','next_fight','reach_boss'].map(k => num(a.targets?.[k] ?? 0))])) : '';
  return `${errors}${rotationInfo}<div class="v4-roles">${cards}</div>${chart}<div class="search-tables">${evaluation}${practice}${local}${behavior}${coach}${updates}</div>`;
}

function selectedV6() {
  return v6Data?.runs.find(r => r.id === state.v6Id) || v6Data?.runs[0];
}

function confirmV6() {
  const active = v6Data.running;
  const label = active ? '停止本次训练' : '新建 V6 训练';
  const note = active
    ? `将在当前批次结束后停止 ${esc(active)}，保留已有文件。本次任务无法断点续训。`
    : '使用 GPU，从冻结的观者基础模型采集 512 个新开局，训练出牌排序网络 24 轮，再用固定的 512 个开局评测。结果写入独立目录，已有模型和报告全部保留。';
  showDialog(label, `<p class="detail-note">${note}</p><div class="v6-actions">
    <button id="v6-cancel" class="search-control">取消</button>
    <button id="v6-confirm" class="search-control">${active ? '确认停止' : '开始训练'}</button></div>`);
  $('#v6-cancel').onclick = () => $('#detail').close();
  $('#v6-confirm').onclick = async () => {
    $('#detail').close();
    if (v6Busy || active !== v6Data.running || state.page !== 'v6') return;
    v6Busy = true;
    render();
    try {
      const r = await fetch('/api/v6-training', {method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({action: active ? 'stop' : 'start'})});
      if (!r.ok) throw Error((await r.json()).error || r.status);
      state.v6Id = '';
      await refresh();
      setTimeout(() => { if (state.page === 'v6') refresh(); }, 3000);
    } catch (e) {
      errorText = 'V6 控制失败，' + e.message;
    } finally {
      v6Busy = false;
      render();
    }
  };
}

function v6Comparison({parent, student, changes}) {
  const line = (model, key, label) => {
    const count = model[key], rate = percent(count, model.games, 1);
    return `<div class="v6-line" aria-label="${label} ${rate}">
      <div><span style="width:${percent(count, model.games)}"></span></div>
      <b>${rate}</b><small>${num(count)} 局</small></div>`;
  };
  const bars = [['第一幕首领', 'act1_boss'], ['进入第二幕', 'act2_reached'], ['进入第三幕', 'act3_reached']]
    .map(([name, key]) => `<div class="v6-pair"><strong>${name}</strong>
      ${line(parent, key, '基础模型')}${line(student, key, 'V6')}</div>`).join('');
  const {n, higher, lower, bootstrap95} = changes;
  return `<section class="panel v6-comparison">
    <div class="panel-head"><div><h2 class="panel-title">${icon('chart')}同种子对照</h2>
    <p class="panel-sub">每组 ${num(n)} 局，按全部评测开局计算到达率</p></div>
    <div class="v6-key"><span>基础模型</span><span>V6 观者</span></div></div>
    ${bars}
    <div class="v6-foot">结束楼层更高 ${num(higher)} 局 · 持平 ${num(n - higher - lower)} 局 · 更低 ${num(lower)} 局
    ${bootstrap95 ? `<br>平均楼层差的 95% 置信区间为 ${num(bootstrap95[0], 2)} 至 ${num(bootstrap95[1], 2)} 层` : ''}</div>
    </section>`;
}

function v6Fit(run) {
  const {fit, training, epochs, weights_ok} = run;
  const error = val => percent(val?.error, 1, 2);
  return `<section class="panel v6-fit">
    <div class="panel-head"><h2 class="panel-title">${icon('eye')}观者 · 出牌排序</h2>
      ${weights_ok ? '<span>权重已核验</span>' : ''}</div>
    <p class="panel-sub">训练数据来自 ${num(training)} 局，按开局拆分训练集与验证集</p>
    <div class="v6-epoch">${fit ? `第 <b>${num(fit.epoch + 1)}</b> / ${num(epochs)} 轮入选` : `共 ${num(epochs)} 轮`}</div>
    ${fit ? `<dl>
      <div><dt>训练局面</dt><dd>${num(fit.training)}</dd></div>
      <div><dt>验证局面</dt><dd>${num(fit.validation)}</dd></div>
      <div><dt>平均分差</dt><dd>${num(fit.baseline?.gap, 2)} → ${num(fit.best?.gap, 2)}</dd></div>
      <div><dt>分差超过 3 分</dt><dd>${error(fit.baseline)} → ${error(fit.best)}</dd></div>
    </dl><p class="panel-sub">验证集上与搜索给出的最高分相比，分差越小越好。</p>` : '<p class="panel-sub">暂无出牌验证数据。</p>'}
    </section>`;
}

function v6Bosses({parent, student}) {
  const names = {Hexaghost:'六火亡魂', 'Slime Boss':'史莱姆老大', 'The Guardian':'守护者',
    Automaton:'铜制机械人偶', Champ:'斗士', Collector:'收藏家', 'Time Eater':'时间吞噬者'};
  const records = [...new Set([...Object.keys(parent.boss), ...Object.keys(student.boss)])].sort();
  const score = b => b ? `${num(b.cleared)} / ${num(b.reached)}` : '—';
  const rows = records.map(key => {
    const a = parent.boss[key], b = student.boss[key], name = key.slice(2);
    return `<tr><td>第 ${esc(key[0])} 幕　${esc(names[name] || name)}</td>
      <td class="num">${score(a)}</td><td class="num">${percent(a?.cleared, a?.reached, 1)}</td>
      <td class="num"><strong>${score(b)}</strong></td><td class="num">${percent(b?.cleared, b?.reached, 1)}</td>
      <td class="num">${num(b?.mean_hp, 1)}</td><td class="num">${num(b?.mean_turns, 1)}</td></tr>`;
  }).join('');
  return table('首领战表现',
    `已重放 ${num(parent.games + student.games)} 局、${num(parent.replayed_actions + student.replayed_actions)} 个动作。胜率按实际遭遇次数计算。`,
    ['首领', '基础胜场 / 遭遇', '基础胜率', 'V6 胜场 / 遭遇', 'V6 胜率', 'V6 平均入场生命', 'V6 平均回合'], rows);
}

function renderV6() {
  const run = selectedV6(), {running, runs, error, stop_requested} = v6Data;
  const active = runs.find(r => r.id === running);
  let html = error ? `<div class="notice">${esc(error)}</div>` : '';
  if (active) {
    const {phase, done, total} = active.progress;
    const stage = {sampling:'采集训练对局', labels:'生成出牌标签', training:'训练排序网络',
      parent:'评测基础模型', student:'评测 V6', complete:'保存报告'};
    html += `<section class="panel v4-rotation" role="status"><div><strong>${stop_requested ? '正在停止' : stage[phase] || '正在启动 V6'}</strong>
      <span>${esc(active.id)}</span></div>${total ? `<progress value="${Number(done)}" max="${Number(total)}"></progress>
      <b>${num(done)} / ${num(total)} ${phase === 'training' ? '轮' : '局'}</b>` : ''}</section>`;
  }
  if (!run) return html + empty('还没有 V6 训练记录。新建训练后可在这里查看进度和评测。');
  if (run.error) return html + empty(run.error);
  if (!run.summary) {
    if (active === run) return html + empty('完成基础模型和 V6 两组评测后，将在这里显示对照结果。');
    return html + empty(run.progress.phase === 'stopped' ? '本次训练已停止。' : '本次记录尚无完整评测结果。');
  }
  const {parent, student: s, changes: c} = run.summary;
  const delta = c.floor_delta > 0 ? '+' : '';
  if (!run.weights_ok) html += '<div class="notice">本地权重缺失或与评测记录不符。以下展示已保存的历史结果。</div>';
  html += `<div class="v6-heading"><h2>${run.original ? '独立评测' : '固定种子复测'} <span class="tag">${num(s.games)} 局</span></h2>
    <span>${badge('complete')} ${running ? '' : '当前无训练任务'}</span></div>
    <div class="kpis">
    ${kpi('平均结束楼层','layers','purple',num(s.mean_floor,2),'层',`基础 ${num(parent.mean_floor,2)} 层 · ${delta}${num(c.floor_delta,2)} 层`)}
    ${kpi('第二幕到达率','chart','mint',percent(s.act2_reached,s.games,1),'',`${num(s.act2_reached)} 局 · 新增 ${num(c.act2.gained)} 局，减少 ${num(c.act2.lost)} 局`)}
    ${kpi('第三幕到达率','flag','blue',percent(s.act3_reached,s.games,1),'',`${num(s.act3_reached)} 局 · 新增 ${num(c.act3.gained)} 局，减少 ${num(c.act3.lost)} 局`)}
    ${kpi('击败第三幕首领','trophy','gold',num(s.wins),`/ ${num(s.games)} 局`,`通关率 ${percent(s.wins,s.games,1)} · 截断 ${num(s.truncated)} 局`)}
    </div>
    <div class="v6-grid">${v6Comparison(run.summary)}${v6Fit(run)}</div>
    ${run.verification ? v6Bosses(run.verification) : ''}`;
  return html;
}

function showSources() {
  dialogArm = null;
  if (state.page === 'v6') {
    const run = selectedV6();
    showDialog('V6 数据源', run ?
      `<p class="detail-note">观者基础模型决定是否出牌、喝药或结束回合。V6 排序网络只选择要出的牌和目标。评测关闭搜索，击败第三幕首领算通关。</p>
      <h3>观者基础权重</h3><p class="source-line">${esc(run.parent)}</p>
      <h3>出牌排序权重</h3><p class="source-line">${esc(run.order)}</p>
      <h3>本次记录</h3><p class="source-line">${esc(run.source)}/</p>
      <p class="detail-note">manifest.json 保存训练与评测种子。fit.json 保存验证指标。summary.json 汇总同种子对照结果。${run.verification ? 'verification.json 记录逐局重放核验。' : ''}</p>
      ${run.games ? `<h3>固定评测种子</h3><p class="source-line">${num(run.seed_start)} – ${num(run.seed_end)}</p>` : ''}
      ${run.summary ? `<h3>排序权重 SHA-256</h3><p class="source-line">${esc(run.summary.sha256)}</p>` : ''}`
      : '<p class="source-line">reports/search_training_v6/</p>');
    return;
  }
  if (['v4','v5'].includes(state.page)) {
    const root = 'reports/search_training_' + state.page + '/';
    showDialog(state.page.toUpperCase() + ' 数据源', '<p class="detail-note">每个角色独立训练，暂停时保存权重、优化器状态和未结束的对局。评估采用固定种子，不计入训练局数。</p>' +
      '<h3>配置与种子</h3><p class="source-line">' + root + 'manifest.json</p>' +
      '<h3>轮训进度与异常</h3><p class="source-line">' + root + ' 下的 rotation.json、events.jsonl 和 diagnostics/</p>' +
      '<h3>训练进度与存档</h3><p class="source-line">' + root + '角色/ 下的 progress.json、commit.json 和 sessions/</p>' +
      '<h3>逐局评估与行为计数</h3><p class="source-line">' + root + '角色/evaluations/</p>');
    return;
  }
  if (state.page === 'search') {
    showDialog('新模型训练数据源', '<p class="detail-note">每个分支单独保存训练权重和逐局种子。每次续训新建一个记录目录。</p>' +
      (searchRun?.v3 ? '<h3>V3 训练进度、种子与逐局结果</h3><p class="source-line">reports/search_training_v3/角色/ 下的 progress.json、commit.json 和 sessions/</p>' : '') +
      '<h3>V2 逐局训练种子</h3><p class="source-line">reports/search_training_v2/分支/sessions/批次/starts/</p>' +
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
  } else if (page === 'v6') {
    subtitle = '观者 · SpireNet 基础模型 + 出牌排序网络 · A0 标准开局 · 无搜索评测';
    html = v6Data ? renderV6() : empty('正在读取 V6 训练记录…');
    if (v6Data) {
      const {running, can_stop, stop_requested, runs} = v6Data;
      const picker = runs.length > 1 ? select('v6Id', 'V6 训练记录',
        runs.map(r => [r.id, r.original ? '首版 · 2026-12-18' : r.id]), selectedV6().id) : '';
      const disabled = v6Busy || (running && (!can_stop || stop_requested));
      controls = `<div class="v6-actions">${picker}<button class="search-control" id="v6-control" ${disabled ? 'disabled' : ''}>
        ${stop_requested ? '正在停止…' : running ? '停止本次训练' : '新建 V6 训练'}</button></div>`;
    }
  } else if (page === 'v4' || page === 'v5') {
    const run = rotationRuns[page], title = page.toUpperCase();
    subtitle = page === 'v5' ? '尖塔一代 · A0 标准开局 · 角色专项训练 · 击败第三幕首领' : '结构化 Transformer · A0 标准开局 · 击败第三幕首领';
    html = run ? renderRotation(run, page) : empty('正在读取 ' + title + ' 训练记录…');
    if (run && !run.lanes.every(a => a.phase === 'complete')) {
      const stopping = run.running && run.stop_requested;
      const label = stopping ? '正在保存…' : (run.running ? '暂停 ' : run.initialized ? '继续 ' : '启动 ') + title;
      controls = `<button class="search-control" id="${page}-control" ${stopping || rotationBusy ? 'disabled' : ''}>${label}</button>`;
    }
  } else if (page === 'search') {
    subtitle = searchRun?.arms.length ? `${esc(searchRun.settings.encoder)} 注意力模型 · 六路独立权重 · 每路 ${esc(gameTick(searchRun.settings.target))}` : '正在读取新模型训练报告…';
    if (searchRun?.v3) subtitle = `structured-v3 · 两路 Transformer · 每路 ${esc(gameTick(searchRun.v3.target))} · 单独统计 V2 历史实验`;
    html = searchRun ? searchTraining(searchRun) : empty('正在读取新模型训练报告…');
    if (searchRun?.arms.length && searchRun.arms.some((a) => a.phase !== 'complete')) {
      const stopping = searchRun.running && searchRun.stop_requested;
      const unfinished = searchRun.arms.filter((a) => a.phase !== 'complete').length;
      const label = stopping ? '正在保存 V2…' : `${searchRun.running ? '暂停' : '继续'} V2（${unfinished} 路）`;
      controls = `<button class="search-control" id="search-control" ${stopping || searchControlBusy ? 'disabled' : ''}>${label}</button>`;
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
  const updated = page === 'v6' ? v6Data : ['v4','v5'].includes(page) ? rotationRuns[page] : page === 'search' ? searchRun : data;
  $('#content').setAttribute('aria-busy', String(!updated));
  const audits = (['search','v4','v5','v6'].includes(page) ? [] : groups)
    .filter((g) => g.audit_error)
    .map((g) => groupName[g.kind] + '核对异常：' + g.audit_error);
  $('#notice').innerHTML = [errorText, ...audits]
    .filter(Boolean)
    .map((msg) => `<div class="notice">${esc(msg)}</div>`)
    .join('');
  if (updated) $('#updated').textContent = '看板读取于 ' + date(updated.time);
  paintIcons();
  drawChart();
  for (const k of ['scope', 'trend', 'metric', 'evalGroup', 'evalMetric', 'stage', 'family', 'diagMetric', 'searchMetric', 'v4Metric', 'v4Mode', 'v6Id']) {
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
  if ($('#v6-control')) $('#v6-control').onclick = confirmV6;
  const control = ['v4','v5'].includes(page) && $('#' + page + '-control');
  if (control) control.onclick = async () => {
    if (rotationBusy) return;
    rotationBusy = true;
    render();
    try {
      const r = await fetch('/api/' + page + '-training', { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action: rotationRuns[page].running ? 'stop' : 'start' }) });
      if (!r.ok) throw Error((await r.json()).error || r.status);
      await refresh();
      setTimeout(() => { if (state.page === page) refresh(); }, 3000);
    } catch (e) {
      errorText = page.toUpperCase() + ' 控制失败，' + e.message;
    } finally {
      rotationBusy = false;
      render();
    }
  };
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
    const page = state.page;
    const [snap, diag, search, rotation, v6] = await Promise.all([
      ['search', 'v4', 'v5', 'v6'].includes(page) ? Promise.resolve(null) : get('/api/snapshot'),
      state.page === 'diagnostics' ? get('/api/diagnostics') : Promise.resolve(null),
      state.page === 'search' ? get('/api/search-training') : Promise.resolve(null),
      ['v4','v5'].includes(page) ? get('/api/' + page + '-training') : Promise.resolve(null),
      page === 'v6' ? get('/api/v6-training') : null,
    ]);
    if (req !== requestId) return;
    if (snap) data = snap;
    if (diag) diagnostic = diag;
    if (search) searchRun = search;
    if (rotation) rotationRuns[page] = rotation;
    if (v6) v6Data = v6;
    errorText = '';
  } catch (e) {
    if (req !== requestId) return;
    if (state.page === 'v5' && e.message === '404' && ['127.0.0.1','localhost'].includes(location.hostname)
        && location.port !== '8769') {
      location.replace('http://127.0.0.1:8769/#v5');
      return;
    }
    if (state.page === 'v4' && e.message === '404' && location.hostname === '127.0.0.1' &&
        location.port !== '8768') {
      // Older local servers still read this updated JS from disk.
      location.replace('http://127.0.0.1:8768/#v4');
      return;
    }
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
