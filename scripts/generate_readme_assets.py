#!/usr/bin/env python3
"""
Deterministic SVG asset generator for NiT_INTERN (Engineering Research Atlas).
Generates paired dark and light SVGs under assets/readme/.
"""

from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent.parent / "assets" / "readme"

THEMES = {
    "dark": {
        "bg": "#0B1420",
        "surface": "#152536",
        "elevated": "#1B3042",
        "teal": "#2DD4BF",
        "amber": "#FBBF24",
        "blue": "#60A5FA",
        "text": "#F1F5F9",
        "muted": "#94A3B8",
        "border": "#304657",
    },
    "light": {
        "bg": "#F8FAFC",
        "surface": "#FFFFFF",
        "elevated": "#EAF0F5",
        "teal": "#0F766E",
        "amber": "#B45309",
        "blue": "#2563EB",
        "text": "#0F172A",
        "muted": "#475569",
        "border": "#CBD5E1",
    },
}


def header(w: int, h: int, t: dict, title: str) -> str:
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{title}">
  <title>{title}</title>
  <defs>
    <pattern id="atlasGrid" width="28" height="28" patternUnits="userSpaceOnUse">
      <path d="M 28 0 L 0 0 0 28" fill="none" stroke="{t['border']}" stroke-width="0.6" opacity="0.45"/>
    </pattern>
    <linearGradient id="atlasGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="{t['teal']}"/>
      <stop offset="100%" stop-color="{t['blue']}"/>
    </linearGradient>
    <marker id="arrTeal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="{t['teal']}"/>
    </marker>
    <marker id="arrAmber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="{t['amber']}"/>
    </marker>
  </defs>
  <rect width="{w}" height="{h}" rx="14" fill="{t['bg']}" stroke="{t['border']}" stroke-width="1.5"/>
  <rect width="{w}" height="{h}" rx="14" fill="url(#atlasGrid)"/>
'''


def build_hero(t: dict) -> str:
    s = header(1200, 340, t, "Engineering Research Atlas — Hybrid GA-GWO Augmentation Selection")
    s += f'''
  <rect x="44" y="42" width="320" height="28" rx="14" fill="{t['surface']}" stroke="{t['teal']}"/>
  <circle cx="62" cy="56" r="4.5" fill="{t['teal']}">
    <animate attributeName="opacity" values="1;0.35;1" dur="2.4s" repeatCount="indefinite"/>
  </circle>
  <text x="76" y="60" font-family="ui-monospace, monospace" font-size="11.5" font-weight="700" fill="{t['teal']}">ENGINEERING RESEARCH ATLAS · NLP</text>

  <text x="44" y="114" font-family="system-ui, sans-serif" font-size="34" font-weight="800" fill="{t['text']}">Nature-Inspired Augmentation</text>
  <text x="44" y="156" font-family="system-ui, sans-serif" font-size="34" font-weight="800" fill="url(#atlasGrad)">Selection for Cyber Banking</text>

  <text x="44" y="198" font-family="system-ui, sans-serif" font-size="15" fill="{t['muted']}">Hybrid Genetic Algorithm &amp; Grey Wolf Optimizer (GA-GWO) with FACI scoring,</text>
  <text x="44" y="220" font-family="system-ui, sans-serif" font-size="15" fill="{t['muted']}">Semantic Validation, Replay Buffer, and Incremental RoBERTa Classification.</text>

  <rect x="44" y="248" width="150" height="32" rx="8" fill="{t['surface']}" stroke="{t['border']}"/>
  <text x="58" y="268" font-family="ui-monospace, monospace" font-size="12" fill="{t['text']}">Hybrid GA-GWO</text>
  <rect x="206" y="248" width="156" height="32" rx="8" fill="{t['surface']}" stroke="{t['border']}"/>
  <text x="220" y="268" font-family="ui-monospace, monospace" font-size="12" fill="{t['text']}">5-Class CFPB</text>
  <rect x="374" y="248" width="158" height="32" rx="8" fill="{t['surface']}" stroke="{t['border']}"/>
  <text x="388" y="268" font-family="ui-monospace, monospace" font-size="12" fill="{t['text']}">8 Baselines</text>

  <!-- Right: GA-GWO Optimization Loop -->
  <g transform="translate(720, 42)">
    <rect x="0" y="0" width="436" height="256" rx="12" fill="{t['surface']}" stroke="{t['border']}"/>
    <text x="18" y="26" font-family="ui-monospace, monospace" font-size="11" font-weight="700" fill="{t['muted']}">ADAPTIVE OPTIMIZATION LOOP</text>

    <line x1="110" y1="88" x2="326" y2="88" stroke="{t['teal']}" stroke-width="2"/>
    <line x1="326" y1="88" x2="326" y2="196" stroke="{t['blue']}" stroke-width="2"/>
    <line x1="326" y1="196" x2="110" y2="196" stroke="{t['amber']}" stroke-width="2"/>
    <line x1="110" y1="196" x2="110" y2="88" stroke="{t['teal']}" stroke-width="2"/>

    <circle r="4.5" fill="{t['teal']}">
      <animateMotion dur="4.2s" repeatCount="indefinite" path="M 110 88 L 326 88 L 326 196 L 110 196 Z"/>
    </circle>

    <rect x="36" y="64" width="148" height="48" rx="8" fill="{t['elevated']}" stroke="{t['teal']}"/>
    <text x="110" y="92" text-anchor="middle" font-family="ui-monospace, monospace" font-size="12" font-weight="700" fill="{t['text']}">FACI Scoring</text>

    <rect x="252" y="64" width="148" height="48" rx="8" fill="{t['elevated']}" stroke="{t['blue']}"/>
    <text x="326" y="92" text-anchor="middle" font-family="ui-monospace, monospace" font-size="12" font-weight="700" fill="{t['text']}">GA-GWO Search</text>

    <rect x="252" y="172" width="148" height="48" rx="8" fill="{t['elevated']}" stroke="{t['amber']}"/>
    <text x="326" y="200" text-anchor="middle" font-family="ui-monospace, monospace" font-size="12" font-weight="700" fill="{t['text']}">Sem. Validator</text>

    <rect x="36" y="172" width="148" height="48" rx="8" fill="{t['elevated']}" stroke="{t['teal']}"/>
    <text x="110" y="200" text-anchor="middle" font-family="ui-monospace, monospace" font-size="12" font-weight="700" fill="{t['text']}">RoBERTa + Replay</text>
  </g>
</svg>'''
    return s


def build_architecture(t: dict) -> str:
    s = header(1200, 290, t, "Master Pipeline Architecture")
    s += f'''
  <text x="40" y="40" font-family="ui-monospace, monospace" font-size="12" font-weight="700" fill="{t['teal']}">MASTER PIPELINE ARCHITECTURE · main.py</text>
'''
    stages = [
        ("1. Data Chunk", "482 / 150 samples", t["teal"]),
        ("2. FACI &amp; Memory", "Complexity + Utility", t["blue"]),
        ("3. Hybrid GA-GWO", "8D Policy Vector", t["amber"]),
        ("4. Augmentor", "BT + BERT Masking", t["teal"]),
        ("5. Sem. Validator", "Entity + Cosine", t["blue"]),
        ("6. Replay + RoBERTa", "Incremental Train", t["amber"]),
    ]
    for i, (name, sub, col) in enumerate(stages):
        x = 40 + i * 190
        s += f'''
  <rect x="{x}" y="86" width="166" height="118" rx="10" fill="{t['surface']}" stroke="{col}" stroke-width="1.5"/>
  <text x="{x + 83}" y="132" text-anchor="middle" font-family="ui-monospace, monospace" font-size="12" font-weight="700" fill="{t['text']}">{name}</text>
  <text x="{x + 83}" y="158" text-anchor="middle" font-family="ui-monospace, monospace" font-size="11" fill="{t['muted']}">{sub}</text>
'''
        if i < len(stages) - 1:
            s += f'<line x1="{x + 166}" y1="145" x2="{x + 186}" y2="145" stroke="{t["teal"]}" stroke-width="2" marker-end="url(#arrTeal)"/>'
    s += f'''
  <text x="40" y="246" font-family="ui-monospace, monospace" font-size="11.5" fill="{t['muted']}">Outputs: results/&lt;baseline&gt;/ (metrics, policy_memory, explanations, statistical_analysis) &amp; visualizations/</text>
</svg>'''
    return s


def build_ga_gwo(t: dict) -> str:
    s = header(1200, 260, t, "Hybrid GA-GWO 8D Search Space and Fitness")
    s += f'''
  <text x="40" y="40" font-family="ui-monospace, monospace" font-size="12" font-weight="700" fill="{t['amber']}">HYBRID GA-GWO OPTIMIZER · 8D BOUNDED POLICY &amp; FITNESS WEIGHTS</text>

  <rect x="40" y="68" width="550" height="156" rx="10" fill="{t['surface']}" stroke="{t['border']}"/>
  <text x="60" y="96" font-family="ui-monospace, monospace" font-size="11.5" font-weight="700" fill="{t['teal']}">8D POLICY BOUNDS (configs/optimizer.yaml)</text>
  <text x="60" y="124" font-family="ui-monospace, monospace" font-size="11.5" fill="{t['text']}">• bt_ratio: [0.0, 1.0]      • bert_ratio: [0.0, 1.0]</text>
  <text x="60" y="148" font-family="ui-monospace, monospace" font-size="11.5" fill="{t['text']}">• budget: [1.0, 5.0]        • mask_prob: [0.05, 0.30]</text>
  <text x="60" y="172" font-family="ui-monospace, monospace" font-size="11.5" fill="{t['text']}">• semantic_thresh: [0.70, 0.95] • entity_weight: [0.5, 1.0]</text>
  <text x="60" y="196" font-family="ui-monospace, monospace" font-size="11.5" fill="{t['text']}">• chunk_priority: [0.0, 1.0]   • lr: [1e-5, 5e-5]</text>

  <rect x="610" y="68" width="550" height="156" rx="10" fill="{t['surface']}" stroke="{t['border']}"/>
  <text x="630" y="96" font-family="ui-monospace, monospace" font-size="11.5" font-weight="700" fill="{t['amber']}">MULTI-OBJECTIVE FITNESS WEIGHTS</text>
  <text x="630" y="124" font-family="ui-monospace, monospace" font-size="12" fill="{t['text']}">0.40 × Classification Improvement</text>
  <text x="630" y="148" font-family="ui-monospace, monospace" font-size="12" fill="{t['text']}">0.20 × Semantic Preservation</text>
  <text x="630" y="172" font-family="ui-monospace, monospace" font-size="12" fill="{t['text']}">0.20 × Entity Preservation (OTP, CARD, MONEY, ORG)</text>
  <text x="630" y="196" font-family="ui-monospace, monospace" font-size="12" fill="{t['muted']}">0.10 × Diversity  |  0.10 × Cost Penalty</text>
</svg>'''
    return s


def build_tech_stack(t: dict) -> str:
    s = header(1200, 230, t, "Technology Ecosystem")
    s += f'<text x="40" y="40" font-family="ui-monospace, monospace" font-size="12" font-weight="700" fill="{t["blue"]}">TECHNOLOGY ECOSYSTEM · VERIFIED REQUIREMENT.TXT</text>'
    cards = [
        ("DEEP LEARNING", "PyTorch", "Transformers (RoBERTa)", t["teal"]),
        ("NLP &amp; AUGMENT", "nlpaug / sacremoses", "spaCy / Tokenizers", t["blue"]),
        ("ML &amp; STATS", "Scikit-learn", "Statsmodels / SciPy", t["amber"]),
        ("GRAPHS &amp; DATA", "NetworkX", "Pandas / NumPy", t["teal"]),
        ("VISUALIZATION", "Matplotlib", "Seaborn / tqdm", t["blue"]),
    ]
    for i, (cat, l1, l2, col) in enumerate(cards):
        x = 40 + i * 226
        s += f'''
  <rect x="{x}" y="66" width="210" height="128" rx="10" fill="{t['surface']}" stroke="{col}"/>
  <text x="{x + 16}" y="96" font-family="ui-monospace, monospace" font-size="10.5" font-weight="700" fill="{col}">{cat}</text>
  <text x="{x + 16}" y="128" font-family="system-ui, sans-serif" font-size="15" font-weight="700" fill="{t['text']}">{l1}</text>
  <text x="{x + 16}" y="154" font-family="ui-monospace, monospace" font-size="12" fill="{t['muted']}">{l2}</text>
'''
    s += "</svg>"
    return s


def build_footer(t: dict) -> str:
    s = header(1200, 140, t, "Engineering Research Atlas Footer")
    s += f'''
  <text x="600" y="56" text-anchor="middle" font-family="system-ui, sans-serif" font-size="20" font-weight="800" fill="url(#atlasGrad)">NiT_INTERN — Engineering Research Atlas</text>
  <text x="600" y="84" text-anchor="middle" font-family="ui-monospace, monospace" font-size="12" fill="{t['muted']}">Hybrid GA-GWO Augmentation Selection · Cyber Banking NLP · Multi-Seed Evaluation</text>
  <text x="600" y="108" text-anchor="middle" font-family="ui-monospace, monospace" font-size="11" fill="{t['teal']}">github.com/Shriram0029/NiT_INTERN</text>
</svg>'''
    return s


ASSETS = {
    "banners/hero": build_hero,
    "architecture/system-architecture": build_architecture,
    "algorithms/ga-gwo-hybrid": build_ga_gwo,
    "technology/tech-stack": build_tech_stack,
    "footer/closing-banner": build_footer,
}


def main() -> None:
    count = 0
    for rel, builder in ASSETS.items():
        for theme_name, palette in THEMES.items():
            svg = builder(palette)
            ET.fromstring(svg)
            out = ROOT / f"{rel}-{theme_name}.svg"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(svg, encoding="utf-8")
            count += 1
    print(f"Generated and XML-validated {count} SVGs under {ROOT}")


if __name__ == "__main__":
    main()
