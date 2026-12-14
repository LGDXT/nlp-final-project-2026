(() => {
  "use strict";

  const targetSelect = document.querySelector("#bert-target");
  const layerStatus = document.querySelector("#bert-layer-status");
  const staticChartEl = document.querySelector("#bert-static-chart");
  const dynamicChartEl = document.querySelector("#bert-dynamic-chart");
  const simBody = document.querySelector("#bert-sim-body");
  const attnSelect = document.querySelector("#bert-attn-select");
  const attnStatus = document.querySelector("#bert-attn-status");
  const attnChartEl = document.querySelector("#bert-attn-chart");

  function loadLocalBert() {
    return new Promise((resolve, reject) => {
      if (window.bertData) {
        resolve(window.bertData);
        return;
      }
      const script = document.createElement("script");
      script.src = "data/bert_data.js";
      script.onload = () => resolve(window.bertData);
      script.onerror = () => reject(new Error("Could not load bert_data.js"));
      document.head.append(script);
    });
  }

  async function readBertExperiment() {
    if (window.location.protocol === "file:") return loadLocalBert();
    const response = await fetch("data/bert_data.json");
    if (response.status === 404) return null;
    if (!response.ok) throw new Error("HTTP " + response.status);
    return response.json();
  }

  function labelName(label) {
    if (label === "normal") return "正常语境";
    if (label === "irony") return "阴阳怪气（贴吧原帖）";
    return "黑话语境（贴吧原帖）";
  }

  function renderSimilarityTable(pairs, selectedLayer) {
    simBody.replaceChildren(
      ...pairs.map((item) => {
        const tr = document.createElement("tr");
        const cells = [
          { text: item.target_word, cls: "" },
          { text: item.sent_a, cls: "" },
          { text: item.sent_b, cls: "" },
          { text: item.word2vec_sim.toFixed(4), cls: "sim-num" },
          { text: item.bert_sim.toFixed(4) + "（第" + selectedLayer + "层）", cls: "sim-num sim-bert" },
        ];
        cells.forEach(({ text, cls }) => {
          const td = document.createElement("td");
          if (cls) td.className = cls;
          td.textContent = text;
          tr.append(td);
        });
        return tr;
      }),
    );
  }

  function initCharts(data) {
    const targetWords = [...new Set(data.contextual_points.map((p) => p.target_word))];
    targetSelect.replaceChildren(
      ...targetWords.map((tw) => {
        const opt = document.createElement("option");
        opt.value = tw;
        opt.textContent = tw;
        return opt;
      }),
    );
    targetSelect.disabled = targetWords.length === 0;

    staticChartEl.hidden = false;
    dynamicChartEl.hidden = false;
    const staticChart = window.echarts.init(staticChartEl);
    const dynamicChart = window.echarts.init(dynamicChartEl);

    function renderComparison(targetWord) {
      const points = data.contextual_points.filter((p) => p.target_word === targetWord);
      const normalPts = points.filter((p) => p.label === "normal");
      const otherPts = points.filter((p) => p.label !== "normal");
      const otherSeriesName = otherPts.some((p) => p.label === "irony")
        ? "阴阳怪气（贴吧）"
        : "黑话语境（贴吧）";

      staticChart.setOption({
        aria: { enabled: true },
        title: {
          text: `Word2Vec：「${targetWord}」静态单点`,
          left: "center",
          top: 10,
          textStyle: { fontSize: 14, color: "#132b2b" },
        },
        grid: { left: "15%", right: "12%", top: 54, bottom: 48 },
        tooltip: {
          trigger: "item",
          renderMode: "richText",
          confine: true,
          formatter: () =>
            `目标词：${targetWord}\n静态词表唯一固定向量\n全部 ${points.length} 条句子完全重合\n跨语境余弦相似度恒为 1.0000`,
        },
        xAxis: { min: -2, max: 2, name: "维度 1", nameLocation: "middle", nameGap: 26 },
        yAxis: { min: -2, max: 2, name: "维度 2", nameLocation: "middle", nameGap: 32 },
        series: [
          {
            type: "scatter",
            symbolSize: 22,
            itemStyle: { color: "#598071" },
            label: {
              show: true,
              position: "top",
              color: "#132b2b",
              formatter: `${targetWord}（${points.length}句重合）`,
            },
            data: [[0, 0]],
          },
        ],
      });

      dynamicChart.setOption({
        aria: { enabled: true },
        title: {
          text: `BERT（第${data.selected_layer}层）：「${targetWord}」动态分布`,
          left: "center",
          top: 10,
          textStyle: { fontSize: 14, color: "#132b2b" },
        },
        legend: { bottom: 8 },
        grid: { left: "15%", right: "12%", top: 54, bottom: 62 },
        tooltip: {
          trigger: "item",
          renderMode: "richText",
          confine: true,
          formatter: ({ data: item }) =>
            `${item.id} · ${labelName(item.label)}\n${item.sentence}`,
        },
        xAxis: {
          name: "PC1",
          nameLocation: "middle",
          nameGap: 24,
          splitLine: { lineStyle: { type: "dashed" } },
        },
        yAxis: {
          name: "PC2",
          nameLocation: "middle",
          nameGap: 32,
          splitLine: { lineStyle: { type: "dashed" } },
        },
        series: [
          {
            name: "正常语境",
            type: "scatter",
            symbolSize: 13,
            itemStyle: { color: "#137765" },
            label: { show: true, position: "top", formatter: ({ data: item }) => item.id },
            data: normalPts.map((p) => ({ value: [p.x, p.y], ...p })),
          },
          {
            name: otherSeriesName,
            type: "scatter",
            symbolSize: 13,
            itemStyle: { color: "#a32751" },
            label: { show: true, position: "top", formatter: ({ data: item }) => item.id },
            data: otherPts.map((p) => ({ value: [p.x, p.y], ...p })),
          },
        ],
      });
    }

    targetSelect.addEventListener("change", () => renderComparison(targetSelect.value));
    if (targetWords.length > 0) renderComparison(targetWords[0]);

    renderSimilarityTable(data.pair_similarities || [], data.selected_layer);
    layerStatus.textContent =
      `已自动选定语义分离最清晰的 BERT 第 ${data.selected_layer} 层（共 ${data.contextual_points.length} 条测试句）。`;

    // Self-Attention 热力图
    const attnExamples = data.attention_examples || [];
    attnSelect.replaceChildren(
      ...attnExamples.map((ex, idx) => {
        const opt = document.createElement("option");
        opt.value = String(idx);
        const tag = ex.label === "normal" ? "正常" : ex.label === "irony" ? "阴阳" : "黑话";
        opt.textContent = `[${ex.target_word} · ${tag}] ${ex.sentence}`;
        return opt;
      }),
    );
    attnSelect.disabled = attnExamples.length === 0;

    attnChartEl.hidden = false;
    const attnChart = window.echarts.init(attnChartEl);

    function renderAttention(index) {
      const ex = attnExamples[index];
      if (!ex) return;
      const heatData = [];
      let maxVal = 0.01;
      for (let r = 0; r < ex.matrix.length; r += 1) {
        for (let c = 0; c < ex.matrix[r].length; c += 1) {
          const val = ex.matrix[r][c];
          if (val > maxVal) maxVal = val;
          heatData.push([c, r, val]);
        }
      }
      attnStatus.textContent = `Layer ${ex.layer}（12 头平均），共 ${ex.tokens.length} 个词元。`;
      attnChart.setOption({
        aria: { enabled: true },
        title: {
          text: `${ex.id} · ${labelName(ex.label)}（目标词：${ex.target_word}）`,
          left: "center",
          top: 10,
          textStyle: { fontSize: 14, color: "#132b2b" },
        },
        tooltip: {
          renderMode: "richText",
          confine: true,
          formatter: ({ data: cell }) =>
            `Query「${ex.tokens[cell[1]]}」→ Key「${ex.tokens[cell[0]]}」\n注意力权重：${cell[2].toFixed(4)}`,
        },
        grid: { top: 48, left: 48, right: 24, bottom: 72 },
        xAxis: {
          type: "category",
          data: ex.tokens,
          axisLabel: { interval: 0, fontSize: 11 },
        },
        yAxis: {
          type: "category",
          data: ex.tokens,
          inverse: true,
          axisLabel: { interval: 0, fontSize: 11 },
        },
        visualMap: {
          min: 0,
          max: Number(Math.min(0.4, Math.max(0.2, maxVal)).toFixed(2)),
          calculable: true,
          orient: "horizontal",
          left: "center",
          bottom: 8,
          inRange: { color: ["#f3f5ef", "#8cc0b2", "#173f38"] },
        },
        series: [{ type: "heatmap", data: heatData }],
      });
    }

    attnSelect.addEventListener("change", () => renderAttention(Number(attnSelect.value)));
    if (attnExamples.length > 0) renderAttention(0);

    const observer = new ResizeObserver(() => {
      staticChart.resize();
      dynamicChart.resize();
      attnChart.resize();
    });
    observer.observe(staticChartEl);
    observer.observe(dynamicChartEl);
    observer.observe(attnChartEl);
  }

  async function loadBertExperiment() {
    let data;
    try {
      data = await readBertExperiment();
    } catch (error) {
      console.error(error);
      layerStatus.textContent = window.location.protocol === "file:"
        ? "无法读取本地 BERT 数据。请确认 web/data 内有 bert_data.js，或使用本地网页地址。"
        : "无法读取 BERT 结果。请检查 web/data/bert_data.json 后刷新。";
      return;
    }
    if (!data) {
      layerStatus.textContent = "运行 scripts/extract_bert.py 后生成的 BERT 数据会在这里显示。";
      return;
    }
    if (!window.echarts) {
      layerStatus.textContent = "BERT 数据已读取，但 ECharts 加载失败。请检查 CDN 连接。";
      return;
    }
    try {
      initCharts(data);
    } catch (error) {
      console.error(error);
      layerStatus.textContent = "已读取 BERT 数据，但图表绘制失败。请刷新页面。";
    }
  }

  loadBertExperiment();
})();
