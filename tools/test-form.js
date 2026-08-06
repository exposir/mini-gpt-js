// 验证 generateForm 的体裁约束：字数、句数、标点结构、押韵、平仄是否达标
import { loadModel, RHYME } from "../gpu/load-model.js";

const TONE = JSON.parse(Deno.readTextFileSync(new URL("../data/tone-map.json", import.meta.url)));
const { poet } = await loadModel("poet-weights-v3-best");
const forms = [
  { name: "五绝", per: 5, lines: 4 },
  { name: "七绝", per: 7, lines: 4 },
  { name: "五律", per: 5, lines: 8 },
  { name: "七律", per: 7, lines: 8 },
];

// 押韵判定：偶数句尾字，第 2 个起都得在锚（第 1 个韵脚）的通押邻居里
const checkRhyme = (poem) => {
  const feet = poem.split("。").filter(g => g).map(g => { const p = g.split("，"); return [...p[p.length - 1]].pop(); });
  const anchor = feet[0];
  const bad = feet.slice(1).filter(f => f !== anchor && !(RHYME[anchor] || "").includes(f));
  return { feet, bad };
};

// 平仄判定：强位（五言 2/4、七言 2/4/6）句内交替 + 对粘 + 白脚仄。
// 与 build-tone.js 的真诗回测同一套算法，真诗基线：强位 96.5% / 白脚 94.1%。
const checkTone = (poem) => {
  const sents = poem.split(/[，。]/).filter(s => s).map(s => [...s]);
  const per = sents[0].length;
  const cols = per === 5 ? [1, 3] : [1, 3, 5];
  const t = (ch) => TONE[ch] === "p" ? true : TONE[ch] === "z" ? false : undefined;
  let hit = 0, all = 0, baiHit = 0, baiAll = 0;
  const t2 = [];
  for (let i = 0; i < sents.length; i++) {
    let t2i = null;
    for (let k = 0; k < cols.length; k++) {
      const v = t(sents[i][cols[k]]);
      if (v !== undefined) { t2i = k % 2 === 0 ? v : !v; break; }
    }
    t2.push(t2i);
    if (t2i !== null) {
      for (let k = 0; k < cols.length; k++) {
        const v = t(sents[i][cols[k]]);
        if (v === undefined) continue;
        all++;
        if (v === (k % 2 === 0 ? t2i : !t2i)) hit++;
      }
    }
    if (i > 0 && i % 2 === 0) {          // 白脚（首句除外的奇数句）
      const v = t(sents[i][per - 1]);
      if (v !== undefined) { baiAll++; if (v === false) baiHit++; }
    }
  }
  // 对粘：对 t2[1]=!t2[0]、t2[3]=!t2[2]…；粘 t2[2]=t2[1]、t2[4]=t2[3]…
  let dzHit = 0, dzAll = 0;
  for (let i = 1; i < t2.length; i++) {
    if (t2[i] === null || t2[i - 1] === null) continue;
    dzAll++;
    const expect = i % 2 === 1 ? !t2[i - 1] : t2[i - 1];
    if (t2[i] === expect) dzHit++;
  }
  return { hit, all, baiHit, baiAll, dzHit, dzAll };
};

let fail = 0;
const N = Number(Deno.args[0]) || 2;    // 每体裁首数：回归用默认 2，平仄统计建议 ≥5
const agg = { hit: 0, all: 0, baiHit: 0, baiAll: 0, dzHit: 0, dzAll: 0 };
for (const f of forms) {
  console.log(`\n===== ${f.name}（每行 ${f.per} 字 × ${f.lines} 行）=====`);
  for (let i = 0; i < N; i++) {
    const p = await poet.generateForm("月", { per: f.per, lines: f.lines });
    const sentences = p.split(/[，。]/).filter(s => s.length);
    const lens = sentences.map(s => [...s].length);
    const okLen = lens.every(n => n === f.per);
    const okCount = sentences.length === f.lines;
    const { feet, bad } = checkRhyme(p);
    const okRhyme = bad.length === 0;
    const tn = checkTone(p);
    for (const k of Object.keys(agg)) agg[k] += tn[k];
    if (!okLen || !okCount || !okRhyme) fail++;
    console.log(`  ${p}`);
    console.log(`     句长 [${lens.join(",")}] ${okLen ? "✓" : "✗"}  句数 ${sentences.length}/${f.lines} ${okCount ? "✓" : "✗"}  韵脚 [${feet.join(",")}] ${okRhyme ? "✓" : "✗ 出韵:" + bad.join(",")}` +
      `  强位 ${tn.hit}/${tn.all}  白脚 ${tn.baiHit}/${tn.baiAll}  对粘 ${tn.dzHit}/${tn.dzAll}`);
  }
}
console.log(`\n平仄汇总：强位 ${(100 * agg.hit / agg.all).toFixed(1)}%  白脚仄 ${(100 * agg.baiHit / agg.baiAll).toFixed(1)}%  对粘 ${(100 * agg.dzHit / agg.dzAll).toFixed(1)}%`);
console.log(`（真诗基线：强位 96.5%  白脚 94.1%）`);

// ---- 藏头：每句首字必须等于指定字，押韵照旧 ----
console.log(`\n===== 藏头 =====`);
for (const [headStr, per] of [["春夏秋冬", 5], ["山高水长", 7]]) {
  const heads = [...headStr];
  const p = await poet.generateForm(heads[0], { per, lines: heads.length, heads });
  const sentences = p.split(/[，。]/).filter(s => s.length);
  const firsts = sentences.map(s => [...s][0]);
  const okHead = firsts.join("") === headStr;
  const okLen = sentences.every(s => [...s].length === per);
  const { feet, bad } = checkRhyme(p);
  const okRhyme = bad.length === 0;
  if (!okHead || !okLen || !okRhyme) fail++;
  console.log(`  ${p}`);
  console.log(`     藏头 [${firsts.join("")}] ${okHead ? "✓" : "✗"}  句长 ${okLen ? "✓" : "✗"}  韵脚 [${feet.join(",")}] ${okRhyme ? "✓" : "✗"}`);
}

console.log(fail === 0 ? "\n硬断言（句长/句数/押韵/藏头）全部通过 ✓" : `\n${fail} 首未达标 ✗`);
Deno.exit(fail === 0 ? 0 : 1);
