"use strict";

const defaultDemo = {
  sentence: ["这人", "真是", "个", "伞兵", "操作", "太", "离谱"],
  window_size: 2,
};
const extraDemos = [
  ["这人", "真是", "个", "傻逼", "操作", "太", "离谱"],
  ["纯纯", "小丑", "操作", "真", "离谱"],
  ["他", "考试", "满分", "真", "聪明"],
  ["你", "可真是", "个", "大聪明", "这都能", "搞砸"],
  ["好家伙", "你", "真", "棒", "又", "搞砸", "了"],
].map((sentence) => ({ sentence, window_size: defaultDemo.window_size }));

const mode = document.querySelector("#mode");
const previous = document.querySelector("#previous");
const next = document.querySelector("#next");
const changeSentence = document.querySelector("#change-sentence");
const changeWords = document.querySelector("#change-words");
const tokens = document.querySelector("#tokens");
const pairs = document.querySelector("#pairs");
const status = document.querySelector("#chart-status");
const chartElement = document.querySelector("#chart");
let primaryDemo = defaultDemo;
let demo = primaryDemo;
let center = 0;

function renderWindow() {
  const context = [];
  const centerWord = demo.sentence[center];
  const blocks = demo.sentence.map((word, index) => {
    const block = document.createElement("span");
    block.className = "token";
    block.textContent = word;
    if (index === center) {
      block.classList.add("center");
      block.setAttribute("aria-current", "step");
    } else if (Math.abs(index - center) <= demo.window_size) {
      block.classList.add("context");
      context.push(word);
    }
    return block;
  });
  tokens.replaceChildren(...blocks);
  const examples = mode.value === "cbow"
    ? [context.join("、") + " → " + centerWord]
    : context.map((word) => centerWord + " → " + word);
  pairs.replaceChildren(...examples.map((example) => {
    const item = document.createElement("li");
    item.textContent = example;
    return item;
  }));
  previous.disabled = center === 0;
  next.disabled = center === demo.sentence.length - 1;
}

previous.addEventListener("click", () => { center -= 1; renderWindow(); });
next.addEventListener("click", () => { center += 1; renderWindow(); });
mode.addEventListener("change", renderWindow);
changeSentence.addEventListener("click", () => {
  const choices = [primaryDemo, ...extraDemos].filter(
    (choice) => choice.sentence.join("|") !== demo.sentence.join("|"),
  );
  demo = choices[Math.floor(Math.random() * choices.length)];
  center = 0;
  renderWindow();
});
renderWindow();

const categories = {
  slang_attack: ["黑话与攻击词", "#a32751"],
  negative_context: ["负面语境", "#b55724"],
  positive: ["正面评价", "#137765"],
  neutral: ["日常中性词", "#315d9b"],
};
const visibleWordLimit = 30;
const focusWords = new Set(["扎啤", "老冯", "伞兵", "小丑"]);

function selectWords(words, previousNames) {
  const pinned = words.filter(({ word }) => focusWords.has(word));
  const optional = words.filter(({ word }) => !focusWords.has(word));
  for (let index = optional.length - 1; index > 0; index -= 1) {
    const other = Math.floor(Math.random() * (index + 1));
    [optional[index], optional[other]] = [optional[other], optional[index]];
  }
  const fresh = optional.filter(({ word }) => !previousNames.has(word));
  const reused = optional.filter(({ word }) => previousNames.has(word));
  return [...pinned, ...fresh, ...reused].slice(0, visibleWordLimit);
}

function axisLimits(words, dimension) {
  const values = words.map((word) => word[dimension]);
  return {
    min: Math.floor(Math.min(...values) - 0.1),
    max: Math.ceil(Math.max(...values) + 0.1),
  };
}

function initializeChart(words) {
  if (!words.length) throw new Error("No representative words found");
  chartElement.hidden = false;
  const chart = window.echarts.init(chartElement);
  const groups = Object.entries(categories).filter(
    ([key]) => words.some((entry) => entry.category === key),
  );
  const series = groups.map(([key, [name, color]]) => ({
    id: key,
    name,
    type: "scatter",
    symbolSize: 11,
    itemStyle: { color },
  }));

  chart.setOption({
    aria: { enabled: true },
    grid: { left: "12%", right: "10%", top: 58, bottom: 55 },
    legend: { top: 10, type: "scroll" },
    xAxis: { name: "PC1", nameLocation: "middle", nameGap: 28, ...axisLimits(words, "x") },
    yAxis: { name: "PC2", nameLocation: "middle", nameGap: 35, ...axisLimits(words, "y") },
    tooltip: {
      trigger: "item",
      renderMode: "richText",
      confine: true,
      formatter: ({ data }) => [data.name, ...data.neighbors.map(
        ({ word, sim }) => word + "  " + sim.toFixed(3),
      )].join("\n"),
    },
    series,
  });

  let previousNames = new Set();
  function redraw() {
    const visible = selectWords(words, previousNames);
    chart.setOption({
      series: groups.map(([key]) => ({
        id: key,
        data: visible.filter((word) => word.category === key).map((word) => ({
          name: word.word,
          value: [word.x, word.y],
          neighbors: word.neighbors,
        })),
      })),
    });
    previousNames = new Set(visible.map(({ word }) => word));
    status.textContent = "显示 " + visible.length + " 个代表词，候选共 " + words.length + " 个。";
  }

  redraw();
  changeWords.disabled = words.length <= visibleWordLimit;
  changeWords.addEventListener("click", redraw);
  new ResizeObserver(() => chart.resize()).observe(chartElement);
}

function loadLocalExperiment() {
  return new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = "data/word2vec_data.js";
    script.onload = () => resolve(window.word2vecData);
    script.onerror = () => reject(new Error("Could not load word2vec_data.js"));
    document.head.append(script);
  });
}

async function readExperiment() {
  if (window.location.protocol === "file:") return loadLocalExperiment();
  const response = await fetch("data/word2vec_data.json");
  if (response.status === 404) return null;
  if (!response.ok) throw new Error("HTTP " + response.status);
  return response.json();
}

async function loadExperiment() {
  let data;
  try {
    data = await readExperiment();
  } catch (error) {
    console.error(error);
    status.textContent = window.location.protocol === "file:"
      ? "无法读取本地图表数据。请确认 web/data 内有 word2vec_data.js，或使用本地网页地址。"
      : "无法读取训练结果。请检查 web/data/word2vec_data.json 后刷新。";
    return;
  }
  if (!data) {
    status.textContent = "训练后生成的图表数据会在这里显示。";
    return;
  }
  try {
    const showingPrimary = demo === primaryDemo;
    primaryDemo = data.sliding_window_demo;
    if (showingPrimary) {
      demo = primaryDemo;
      center = Math.min(center, demo.sentence.length - 1);
      renderWindow();
    }
    if (!window.echarts) {
      status.textContent = "训练数据已读取，但 ECharts 加载失败。请检查 CDN 连接。";
      return;
    }
    initializeChart(data.words);
  } catch (error) {
    console.error(error);
    status.textContent = "已读取训练数据，但散点图绘制失败。请刷新页面。";
  }
}

loadExperiment();
