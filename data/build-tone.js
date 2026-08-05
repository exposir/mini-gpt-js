// ============================================================
// build-tone.js —— 从语料自举平仄表（零外部依赖，与 build-rhyme 同思路）
//
// 没有韵书，每个字的平仄从近体诗自身的结构里学：
//   种子1: 近体诗押平声韵 → 韵脚字必平（海量强证据）
//   种子2: 白脚（3/5/7 句尾）必仄（首句可入韵，不投）
//   传播:  韵句（偶数句）的强位天然交替——五言 2/4 相反、七言 2/4/6 交替，
//          且韵句变格极少（犯孤平是大忌）。句内只要有一个强位字已知，
//          全句强位谱即定，给未知字投票。出句变格常见（如「平平仄平仄」），
//          只吃「对」的第 2 字票（与对句第 2 字相反），4/6 位不投。
//   迭代:  每轮把高置信字并入已知集重扫，覆盖率滚雪球。
//
// 两读字（看/听/望…）投票天然分裂 → 置信不足 → 不入表 = 生成时不约束。
// 诚实面对模糊比硬标错强。
//
// 验收（防循环论证）：
//   1) 入声探针：白/一/月/国…现代读平、古音属仄——拼音方案必错，
//      自举若标对，说明真学到了古音
//   2) 真诗合律率：用最终表回测真诗强位，应显著高于随机（50%）
//
// 用法: deno run --allow-read --allow-write data/build-tone.js
// ============================================================
const MIN_VOTES = 5;      // 票数下限
const CONF = 0.85;        // 置信阈值：最高票占比
const ROUNDS = 4;         // 传播轮数

const src = new URL("./poems-tangsong.txt", import.meta.url);
const lines = Deno.readTextFileSync(src).split("\n");

// 结构判定与 build-rhyme.js 一致：恰 4/8 句、每句同为 5/7 字
const poems = [];
for (const line of lines) {
  const t = line.trim();
  if (!t) continue;
  const sents = t.split(/[，。]/).filter((s) => s);
  if (sents.length !== 4 && sents.length !== 8) continue;
  const n = [...sents[0]].length;
  if (n !== 5 && n !== 7) continue;
  if (!sents.every((s) => [...s].length === n)) continue;
  poems.push({ sents: sents.map((s) => [...s]), per: n });
}

// ---- 投票器：种子票固定累积，派生票每轮基于最新已知集全量重算 ----
const seedVotes = new Map();    // 字 → { p, z }
const vote = (map, ch, isPing) => {
  let v = map.get(ch);
  if (!v) { v = { p: 0, z: 0 }; map.set(ch, v); }
  isPing ? v.p++ : v.z++;
};
for (const { sents, per } of poems) {
  for (let i = 0; i < sents.length; i++) {
    const last = sents[i][per - 1];
    if (i % 2 === 1) vote(seedVotes, last, true);        // 韵脚必平
    else if (i > 0) vote(seedVotes, last, false);        // 白脚必仄（首句不投）
  }
}

// 强位（0-based 列）：五言 [1,3]，七言 [1,3,5]；交替规律：
// 第 2 字平仄 T → 强位序号 k 的平仄 = (k 偶 ? T : !T)
const strongCols = (per) => (per === 5 ? [1, 3] : [1, 3, 5]);

const resolve = (votes) => {
  const known = new Map();     // 字 → true(平)/false(仄)
  for (const [ch, v] of votes) {
    const total = v.p + v.z;
    if (total < MIN_VOTES) continue;
    if (v.p / total >= CONF) known.set(ch, true);
    else if (v.z / total >= CONF) known.set(ch, false);
  }
  return known;
};

let known = resolve(seedVotes);
for (let r = 0; r < ROUNDS; r++) {
  const derived = new Map();
  for (const { sents, per } of poems) {
    const cols = strongCols(per);
    const t2 = new Array(sents.length).fill(null);    // 每句第 2 字的平仄
    // 韵句：句内任一已知强位反推 t2，再给全句强位投票
    for (let i = 1; i < sents.length; i += 2) {
      for (let k = 0; k < cols.length; k++) {
        const t = known.get(sents[i][cols[k]]);
        if (t !== undefined) { t2[i] = k % 2 === 0 ? t : !t; break; }
      }
      if (t2[i] === null) continue;
      for (let k = 0; k < cols.length; k++) {
        const expect = k % 2 === 0 ? t2[i] : !t2[i];
        vote(derived, sents[i][cols[k]], expect);
      }
    }
    // 出句：只吃「对」的第 2 字票（4/6 位变格常见，不投）
    for (let i = 0; i < sents.length; i += 2) {
      if (t2[i + 1] !== null) vote(derived, sents[i][cols[0]], !t2[i + 1]);
    }
  }
  // 合并种子+派生重新判定
  const merged = new Map();
  for (const [ch, v] of seedVotes) merged.set(ch, { ...v });
  for (const [ch, v] of derived) {
    let m = merged.get(ch);
    if (!m) { m = { p: 0, z: 0 }; merged.set(ch, m); }
    m.p += v.p; m.z += v.z;
  }
  const next = resolve(merged);
  console.log(`第 ${r + 1} 轮：已知 ${known.size} → ${next.size} 字`);
  if (next.size === known.size) { known = next; break; }
  known = next;
}

// ---- 落盘：p=平 z=仄；两可/低置信不写入（生成时不约束）----
const out = {};
for (const [ch, isPing] of [...known.entries()].sort()) out[ch] = isPing ? "p" : "z";
const dst = new URL("./tone-map.json", import.meta.url);
Deno.writeTextFileSync(dst, JSON.stringify(out));

const nPing = [...known.values()].filter(Boolean).length;
console.log(`\n平 ${nPing} 字 / 仄 ${known.size - nPing} 字，共 ${known.size} 字（${(Deno.statSync(dst).size / 1024).toFixed(0)}KB）`);

// ---- 验收 1：入声探针（现代拼音读平、古音属仄的字，拼音方案必错）----
const probes = [
  ["入声(应仄)", ["白", "一", "月", "国", "独", "石", "竹", "菊", "别", "拂"]],
  ["常用平", ["天", "风", "山", "花", "春", "人", "云", "秋"]],
  ["常用仄", ["日", "水", "夜", "雪", "去", "上", "下", "落"]],
  ["两读(宜缺席)", ["看", "听", "望", "过", "醒"]],
];
for (const [label, chars] of probes) {
  const row = chars.map((c) => `${c}:${out[c] === "p" ? "平" : out[c] === "z" ? "仄" : "—"}`).join(" ");
  console.log(`  ${label.padEnd(10)} ${row}`);
}

// ---- 验收 2：真诗强位合律率（随机表≈50%，表越准该值越高）----
let hit = 0, miss = 0, baiOK = 0, baiAll = 0;
for (const { sents, per } of poems) {
  const cols = strongCols(per);
  for (let i = 0; i < sents.length; i++) {
    // 每句独立：由第一个已知强位定 t2，检查其余已知强位是否符合交替
    let t2 = null;
    for (let k = 0; k < cols.length; k++) {
      const t = known.get(sents[i][cols[k]]);
      if (t !== undefined) { t2 = k % 2 === 0 ? t : !t; break; }
    }
    if (t2 === null) continue;
    for (let k = 0; k < cols.length; k++) {
      const t = known.get(sents[i][cols[k]]);
      if (t === undefined) continue;
      const expect = k % 2 === 0 ? t2 : !t2;
      t === expect ? hit++ : miss++;
    }
    if (i > 0 && i % 2 === 0) {   // 白脚仄率（首句除外的奇数句，0-based 偶）
      const t = known.get(sents[i][per - 1]);
      if (t !== undefined) { baiAll++; if (t === false) baiOK++; }
    }
  }
}
console.log(`\n真诗回测：强位句内一致率 ${(100 * hit / (hit + miss)).toFixed(1)}%（${(hit + miss).toLocaleString()} 个可判定位）`);
console.log(`          白脚仄率 ${(100 * baiOK / baiAll).toFixed(1)}%（${baiAll.toLocaleString()} 个可判定白脚）`);
