import matplotlib
matplotlib.use('Agg')

import os
import base64
from io import BytesIO
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from analyzer import GaitAnalyzer

# Шрифт с поддержкой кириллицы
plt.rcParams['font.family'] = 'DejaVu Sans'


def _fig_b64(fig):
    buf = BytesIO()
    fig.savefig(buf, format='png', dpi=120, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()


def _build_figures(ga):
    imgs = {}
    color = '#1f77b4'

    a3 = ga.knee_angles_3d()
    a2 = ga.knee_angles_sagittal()

    # 1. Гониограммы
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('Гониограммы коленного сустава', fontsize=14, fontweight='bold')
    axes[0, 0].plot(ga.t, a3['Left'], color=color, alpha=0.8, label=ga.name)
    axes[0, 1].plot(ga.t, a3['Right'], color=color, alpha=0.8, label=ga.name)
    axes[1, 0].plot(ga.t, a2['Left'], color=color, alpha=0.8, label=ga.name)
    axes[1, 1].plot(ga.t, a2['Right'], color=color, alpha=0.8, label=ga.name)
    for j, side in enumerate(['Левое', 'Правое']):
        axes[0, j].set_title(f'3D — {side}')
        axes[1, j].set_title(f'2D сагиттальный — {side}')
        for r in range(2):
            axes[r, j].set_ylabel('Угол (\u00b0)')
            axes[r, j].legend(fontsize=8)
        axes[1, j].set_xlabel('Время (с)')
    fig.tight_layout()
    imgs['gonio'] = _fig_b64(fig)

    # 2. 3D vs 2D
    comp_lines = []
    fig, axes = plt.subplots(1, 2, figsize=(16, 5), squeeze=False)
    fig.suptitle('3D vs 2D (сагиттальный)', fontsize=14, fontweight='bold')
    for j, side in enumerate(['Left', 'Right']):
        label_ru = 'Левое' if side == 'Left' else 'Правое'
        ax = axes[0, j]
        ax.plot(ga.t, a3[side], label='3D', alpha=0.8)
        ax.plot(ga.t, a2[side], label='2D сагиттальный', alpha=0.8, linestyle='--')
        ax.set_title(f'{ga.name} — {label_ru}')
        ax.set_ylabel('Угол (\u00b0)')
        ax.set_xlabel('Время (с)')
        ax.legend(fontsize=8)
    for side in ['Left', 'Right']:
        label_ru = 'Лев.' if side == 'Left' else 'Прав.'
        r_val = np.corrcoef(a3[side], a2[side])[0, 1]
        d = a3[side] - a2[side]
        comp_lines.append(
            f'{ga.name} | {label_ru}: r={r_val:.4f}, '
            f'&Delta; среднее={np.mean(d):.2f}&deg;, '
            f'&Delta; макс={np.max(np.abs(d)):.2f}&deg;')
    fig.tight_layout()
    imgs['3dvs2d'] = _fig_b64(fig)

    # 3. Траектории голеностопа
    ad = ga.ankle_data()
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Траектории голеностопа', fontsize=14, fontweight='bold')
    keys_yl = [('X', 'X (мм)'), ('height', 'Высота (мм)'), ('Z', 'Z — глубина (мм)')]
    for j, (k, yl) in enumerate(keys_yl):
        axes[0, j].plot(ga.t, ad['Left'][k], color=color, alpha=0.7, label=ga.name)
        axes[1, j].plot(ga.t, ad['Right'][k], color=color, alpha=0.7, label=ga.name)
    for j, (_, yl) in enumerate(keys_yl):
        axes[0, j].set_title(f'Левый голеностоп — {yl}')
        axes[1, j].set_title(f'Правый голеностоп — {yl}')
        axes[1, j].set_xlabel('Время (с)')
        for r in range(2):
            axes[r, j].set_ylabel(yl)
            axes[r, j].legend(fontsize=7)
    fig.tight_layout()
    imgs['ankle'] = _fig_b64(fig)

    # 4. Детекция шагов
    steps = ga.detect_steps()
    fig, axes = plt.subplots(1, 2, figsize=(16, 5), squeeze=False)
    fig.suptitle('Детекция циклов шага', fontsize=14, fontweight='bold')
    for j, side in enumerate(['Left', 'Right']):
        label_ru = 'Левое' if side == 'Left' else 'Правое'
        ax = axes[0, j]
        ax.plot(ga.t, ad[side]['Y'], color='steelblue', alpha=0.7, label='Ankle Y')
        strikes = steps[side]['strikes']
        if len(strikes) > 0:
            ax.plot(ga.t[strikes], ad[side]['Y'][strikes], 'rv', markersize=8,
                    label=f'Контакты ({len(strikes)})')
        ax2 = ax.twinx()
        ax2.plot(ga.t, steps[side]['velocity'], color='orange', alpha=0.35)
        ax2.set_ylabel('Скорость (мм/с)', color='orange')
        ax.set_title(f'{ga.name} — {label_ru}')
        ax.set_ylabel('Ankle Y (мм)')
        ax.set_xlabel('Время (с)')
        ax.legend(loc='upper left', fontsize=8)
    fig.tight_layout()
    imgs['steps'] = _fig_b64(fig)

    # 5. Качество
    q = ga.quality()
    jt_labels = ['Таз', 'Бедро Л', 'Бедро П', 'Колено Л', 'Колено П', 'Лодыжка Л', 'Лодыжка П']
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    x = np.arange(len(jt_labels))
    vals = [q['rms_joints'][jt] for jt in GaitAnalyzer.JOINTS]
    axes[0].bar(x, vals, 0.6, label=ga.name, alpha=0.8, color=color)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(jt_labels, rotation=45)
    axes[0].set_ylabel('RMS (мм)')
    axes[0].set_title('Шум фильтрации по суставам')
    axes[0].legend(fontsize=8)
    axes[1].axis('off')
    q_metrics = ['FPS', 'RMS (мм)', 'Аномалии %', 'Пропуски %']
    q_data = [[f'{q["fps"]:.1f}', f'{q["rms_mm"]:.2f}',
               f'{q["anomaly_pct"]:.1f}', f'{q["nan_pct"]:.1f}']]
    tbl = axes[1].table(cellText=q_data, colLabels=q_metrics,
                        rowLabels=[ga.name], loc='center', cellLoc='center')
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1.2, 1.5)
    axes[1].set_title('Метрики качества', pad=20)
    fig.tight_layout()
    imgs['quality'] = _fig_b64(fig)

    # 6. Эффект фильтра
    fig, ax = plt.subplots(1, 1, figsize=(16, 4))
    fig.suptitle('До / после фильтра Баттерворта — Ankle Left Y',
                 fontsize=14, fontweight='bold')
    ax.plot(ga.t, ga._jt_raw('Ankle_Left')[:, 1], alpha=0.5, linewidth=0.8,
            label='До фильтрации')
    ax.plot(ga.t, ga._jt('Ankle_Left')[:, 1], alpha=0.9, linewidth=1.2,
            label='После фильтрации')
    ax.set_ylabel('Y (мм)')
    ax.set_xlabel('Время (с)')
    ax.legend(fontsize=8)
    fig.tight_layout()
    imgs['filter'] = _fig_b64(fig)

    return imgs, comp_lines


def _build_spatiotemporal_html(ga):
    st = ga.spatiotemporal()
    parts = [f'<h3>{ga.name}</h3><ul>']
    for side in ['Left', 'Right']:
        p = st[side]
        s = 'Л' if side == 'Left' else 'П'
        if p['n_steps'] >= 2:
            ct, sl = p['cycle_times'], p['step_lengths']
            parts.append(
                f'<li>[{s}] Шагов: {p["n_steps"]}, '
                f'Цикл: {np.mean(ct):.2f} &plusmn; {np.std(ct):.2f} с, '
                f'Длина: {np.mean(sl):.0f} &plusmn; {np.std(sl):.0f} мм, '
                f'Каденс: {p["cadence"]:.1f} шаг/мин</li>')
        else:
            parts.append(f'<li>[{s}] Шагов: {p["n_steps"]} — недостаточно</li>')
    parts.append(f'<li>Скорость таза: {st["pelvis_speed"]:.1f} мм/с</li></ul>')
    return '\n'.join(parts)


def generate_report(csv_path, output_html_path, cutoff=6.0, order=4):
    ga = GaitAnalyzer(csv_path, cutoff=cutoff, order=order)

    imgs, comp_lines = _build_figures(ga)

    row = ga.summary()
    sdf = pd.DataFrame([row])
    if 'File' in sdf.columns:
        sdf = sdf.set_index('File')
    table_html = sdf.T.to_html()

    spatio_html = _build_spatiotemporal_html(ga)
    now = datetime.now().strftime('%Y-%m-%d %H:%M')

    html = f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>Анализ походки — {now}</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
       max-width: 1200px; margin: 0 auto; padding: 20px 30px; color: #333; background: #fff; }}
h1 {{ border-bottom: 3px solid #2c3e50; padding-bottom: 10px; }}
h2 {{ color: #2c3e50; border-bottom: 1px solid #ddd; padding-bottom: 6px; margin-top: 40px; }}
h3 {{ color: #555; }}
table {{ border-collapse: collapse; width: 100%; margin: 15px 0; font-size: 13px; }}
th, td {{ border: 1px solid #ddd; padding: 6px 10px; text-align: center; }}
th {{ background: #f7f7f7; font-weight: 600; }}
tr:nth-child(even) {{ background: #fafafa; }}
img {{ max-width: 100%; height: auto; margin: 10px 0; border: 1px solid #eee; border-radius: 4px; }}
.meta {{ color: #888; font-size: 0.9em; margin-bottom: 20px; }}
ul {{ line-height: 1.8; }}
@media print {{ body {{ max-width: none; }} img {{ page-break-inside: avoid; }} }}
</style>
</head>
<body>
<h1>Биомеханический анализ нижних конечностей</h1>
<p class="meta">{now} &bull; Файл: {ga.name} &bull;
   Фильтр Баттерворта {cutoff} Гц, порядок {order}</p>

<h2>Сводная таблица</h2>
{table_html}

<h2>Гониограммы коленного сустава</h2>
<img src="data:image/png;base64,{imgs['gonio']}">

<h2>3D vs 2D — сравнение подходов</h2>
<img src="data:image/png;base64,{imgs['3dvs2d']}">
<ul>{''.join(f'<li>{l}</li>' for l in comp_lines)}</ul>

<h2>Траектории голеностопа</h2>
<img src="data:image/png;base64,{imgs['ankle']}">

<h2>Детекция циклов шага</h2>
<img src="data:image/png;base64,{imgs['steps']}">
{spatio_html}

<h2>Качество трекинга</h2>
<img src="data:image/png;base64,{imgs['quality']}">

<h2>Эффект фильтра Баттерворта</h2>
<img src="data:image/png;base64,{imgs['filter']}">

<p class="meta" style="margin-top: 40px; border-top: 1px solid #eee; padding-top: 10px;">
Depth-камера body tracking &bull; Savitzky-Golay детрендирование &bull; Автогенерация GaitTracker</p>
</body>
</html>"""

    os.makedirs(os.path.dirname(os.path.abspath(output_html_path)), exist_ok=True)
    with open(output_html_path, 'w', encoding='utf-8') as f:
        f.write(html)

    size_kb = os.path.getsize(output_html_path) / 1024
    return output_html_path, size_kb
