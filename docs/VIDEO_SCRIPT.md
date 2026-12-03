# Video script (2:30)

| Time | Visual | Voice-over |
|---|---|---|
| 0:00-0:15 | Farmer + phone, then a misread price chart | "A farmer asks an AI which crop sold higher. If the AI misreads the chart, he sells at the wrong time. How do we test that reliably?" |
| 0:15-0:35 | Slide: pipeline diagram | "We built Visual Task Factory: it generates mandi price charts, questions, and answers that are verifiable by construction." |
| 0:35-1:00 | Terminal: `make generate`; show 4 charts easy -> extreme | "Every chart starts as a JSON spec. The answer is computed from the spec, never from a model. Seven question types, seven difficulty knobs, four presets." |
| 1:00-1:30 | Gate funnel chart (`funnel.json`) + CV overlay | "Three gates. Blind test: if a model can answer without the image, we drop it. Evidence check: no ties, no bar hidden by the legend. And classical computer vision, no ML, re-measures the bars and must reach the same answer." |
| 1:30-1:50 | Human audit result | "A human audit of 120 random tasks agrees with our reference answers 87.5 percent of the time. Almost all the misses are exact-difference questions on unlabelled bars, where people can only estimate." |
| 1:50-2:15 | Accuracy-vs-difficulty plot, heatmap, failure gallery | "We tested Gemini 3.5 Flash-Lite on 220 verified charts. It gets 100 percent on easy charts, but only 91 percent on extreme ones. Half of its mistakes are scale misreads: it reads the axis wrong. Truncated axes and rotated labels hurt most, but small samples mean we report confidence intervals, not headlines." |
| 2:15-2:30 | Gradio demo + repo link | "Everything is reproducible from a seed. Dataset, code and demo are open. Thank you." |

All numbers filled (audit: 105/120 = 87.5%).
