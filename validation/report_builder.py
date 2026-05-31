import os
import json
from datetime import datetime

import numpy as np

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(CURRENT_DIR, "results")
JSON_PATH = os.path.join(RESULTS_DIR, "summary_data.json")
OUTPUT_HTML = os.path.join(RESULTS_DIR, "report_ZED_vs_Vicon.html")

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ru">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Биомеханическая Валидация ZED 2i vs Vicon</title>
    <style>
        :root {{
            --bg-color: #f8fafc;
            --surface-color: #ffffff;
            --text-color: #1e293b;
            --text-muted: #64748b;
            --accent-color: #2563eb;
            --success-color: #16a34a;
            --warning-color: #d97706;
            --danger-color: #dc2626;
            --border-color: #e2e8f0;
        }}
        body {{
            font-family: 'Merriweather', 'Georgia', serif;
            background-color: var(--bg-color);
            color: var(--text-color);
            margin: 0;
            padding: 0;
            line-height: 1.6;
        }}
        h1, h2, h3, h4 {{ font-family: 'Inter', -apple-system, sans-serif; }}
        .header {{
            background-color: var(--surface-color);
            padding: 2.5rem;
            text-align: center;
            border-bottom: 1px solid var(--border-color);
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
        }}
        .header h1 {{ margin: 0; font-weight: 800; font-size: 2.5rem; color: #0f172a; }}
        .header p {{ color: var(--text-muted); margin-top: 0.5rem; font-family: 'Inter', sans-serif; }}
        
        .container {{ max-width: 1100px; margin: 0 auto; padding: 2rem; }}
        
        .conclusion-box {{
            background-color: #eff6ff;
            border-left: 4px solid var(--accent-color);
            padding: 1.5rem;
            margin-bottom: 2.5rem;
            border-radius: 0 8px 8px 0;
            font-family: 'Inter', sans-serif;
        }}
        .conclusion-box h2 {{ margin-top: 0; color: var(--accent-color); font-size: 1.3rem; }}
        
        .section {{
            background-color: var(--surface-color);
            border-radius: 8px;
            padding: 2.5rem;
            margin-bottom: 2.5rem;
            border: 1px solid var(--border-color);
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        }}
        .section-header {{ border-bottom: 2px solid var(--border-color); padding-bottom: 0.5rem; margin-bottom: 1.5rem; }}
        .section-header h2 {{ margin: 0; font-size: 1.8rem; color: #1e293b; }}
        
        table {{ width: 100%; border-collapse: collapse; margin-top: 1rem; font-family: 'Inter', sans-serif; }}
        th, td {{ padding: 12px; text-align: left; border-bottom: 1px solid var(--border-color); }}
        th {{ color: var(--text-muted); font-weight: 600; text-transform: uppercase; font-size: 0.8rem; background-color: #f8fafc; }}
        tr:hover {{ background-color: #f1f5f9; }}
        
        .badge {{ padding: 4px 8px; border-radius: 4px; font-size: 0.85rem; font-weight: 600; }}
        .badge.good {{ background-color: #dcfce7; color: var(--success-color); }}
        .badge.warn {{ background-color: #fef3c7; color: var(--warning-color); }}
        
        .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 2rem; margin-top: 1.5rem; }}
        .grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 1.5rem; margin-top: 1.5rem; }}
        
        .plot-container {{ background: #fff; border-radius: 8px; overflow: hidden; padding: 10px; border: 1px solid var(--border-color); text-align: center; }}
        .plot-container img {{ max-width: 100%; height: auto; display: inline-block; border-radius: 4px; }}
        .plot-title {{ text-align: center; margin-top: 10px; font-weight: 600; font-family: 'Inter', sans-serif; font-size: 0.95rem; }}
        .plot-desc {{ font-size: 0.85rem; color: var(--text-muted); margin-top: 5px; }}
    </style>
</head>
<body>
    <div class="header">
        <h1>Биомеханическая Валидация ZED 2i vs Vicon</h1>
        <p>Отчет по прямому сравнению безмаркерной системы (ZED) с оптическим эталоном (Vicon)</p>
        <p style="font-size: 0.85rem;">Сгенерировано: {date} | Обработано записей: {count}</p>
    </div>
    
    <div class="container">
        <div class="conclusion-box">
            <h2>Что такое валидация и о чём этот отчёт</h2>
            <p>Сравниваем безмаркерную систему <b>ZED 2i</b> (RGB-D камера + нейросетевой скелет BODY_38) с золотым стандартом — оптической маркерной системой <b>Vicon</b>. Vicon выдаёт центры суставов на основе модели Plug-in-Gait; ZED — на основе нейросети с включённой инверсной кинематикой (body fitting). Цель — оценить, насколько ZED можно использовать вместо Vicon для оценки походки у пациентов с ДЦП.</p>
            <p>Данные проходят через единый пайплайн: синхронизация по прыжку и кросс-корреляции таза → совмещение систем координат жёстким Прокрустом на статическом окне → расчёт суставных углов и позиционных ошибок → нормирование по циклу шага.</p>
        </div>

        <div class="section" style="background: #fffbeb; border-left: 4px solid #d97706;">
            <h2 style="margin-top:0;color:#92400e;font-family:'Inter';">Глоссарий — что значат сокращения и метрики</h2>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:1.5rem 2rem;font-family:'Inter';font-size:0.92rem;">
                <div>
                    <h4 style="margin:0 0 0.3rem 0;">Метрики ошибки</h4>
                    <ul style="padding-left:1.2rem;margin:0;">
                        <li><b>Среднеквадратичная ошибка / RMSE</b> — ключевая цифра: «насколько в среднем ZED промахивается». Чувствительна к выбросам.</li>
                        <li><b>Средняя абсолютная ошибка / MAE</b> — аналог RMSE без квадратов; устойчивее к выбросам.</li>
                        <li><b>Медиана / Median</b> — 50-й перцентиль. «Типичная» ошибка: половина значений ниже, половина выше.</li>
                        <li><b>95-й перцентиль / p95</b> — ошибка, которую <i>не</i> превышают 95% измерений; «худший правдоподобный случай».</li>
                        <li><b>Максимум / max</b> — «худший кадр».</li>
                        <li><b>СКО по осям / RMSE-X, RMSE-Y, RMSE-Z</b> — RMSE по отдельной оси: Z — вертикаль, X и Y — горизонталь.</li>
                    </ul>
                </div>
                <div>
                    <h4 style="margin:0 0 0.3rem 0;">Метрики согласия</h4>
                    <ul style="padding-left:1.2rem;margin:0;">
                        <li><b>Коэффициент множественной корреляции / CMC</b> (Kadaba 1989) — сходство формы двух кривых. >0.95 — отлично, >0.85 — хорошо, <0.7 — плохо.</li>
                        <li><b>Внутриклассовая корреляция / ICC(2,1)</b> (Shrout & Fleiss 1979) — надёжность согласия двух измерений. >0.75 — хорошо.</li>
                        <li><b>Систематическое смещение / Bias</b> — среднее (ZED − Vicon). +5° означает, что ZED систематически завышает на 5°.</li>
                        <li><b>Метод Бланда-Альтмана / Bland-Altman</b> — график разности vs среднего, с пределами ±1.96σ (95% доверит. границы согласия).</li>
                        <li><b>Доверительный интервал / 95% CI (bootstrap)</b> — границы, полученные пересэмплированием циклов шага.</li>
                    </ul>
                </div>
                <div>
                    <h4 style="margin:0 0 0.3rem 0;">Цикл шага</h4>
                    <ul style="padding-left:1.2rem;margin:0;">
                        <li><b>Удар пятки / Heel-strike (HS)</b> — момент касания пяткой пола; начало цикла шага. Детектируется как локальный минимум вертикальной координаты пятки/голеностопа.</li>
                        <li><b>HS до фильтра / HS raw</b> — все найденные минимумы.</li>
                        <li><b>HS после фильтра / HS filtered</b> — после отсева нефизиологических циклов (длительность вне 0.3–1.6 с).</li>
                        <li><b>Длительность цикла / cycle duration (dur)</b> — от HS до следующего HS той же ноги.</li>
                        <li><b>Гониограмма / goniogram</b> — график «угол сустава vs фаза цикла шага» (0–100%).</li>
                    </ul>
                </div>
                <div>
                    <h4 style="margin:0 0 0.3rem 0;">Совмещение систем координат</h4>
                    <ul style="padding-left:1.2rem;margin:0;">
                        <li><b>Жёсткое совмещение / Procrustes (rigid)</b> — поиск поворота и сдвига, лучше всего совмещающего ZED и Vicon. <i>Без масштаба.</i></li>
                        <li><b>Масштабный коэффициент / s_diag</b> — диагностический параметр: Procrustes <i>с</i> масштабом. Показывает калибровочное расхождение. Норма ≈1.0; &lt;0.95 или &gt;1.05 — флаг калибровки.</li>
                        <li><b>Статическое окно / static window</b> — фрагмент стойки/T-позы, на котором подбирается совмещение. Подбирать на ходьбе нельзя (утечка данных).</li>
                        <li><b>Окно оценки / eval mask</b> — кадры, на которых считаются метрики (исключая статическое окно ±2 с).</li>
                    </ul>
                </div>
            </div>
        </div>

        {content}
    </div>
</body>
</html>
"""

def generate_report():
    if not os.path.exists(JSON_PATH):
        print("Данные не найдены! Сначала запустите compare_vicon_zed.py")
        return
        
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    content = ""
    
    JOINT_RU_LOCAL = {
        "LHIP": "Тазобедренный (лев.)", "RHIP": "Тазобедренный (прав.)",
        "LKNE": "Коленный (лев.)", "RKNE": "Коленный (прав.)",
        "LANK": "Голеностоп (лев.)", "RANK": "Голеностоп (прав.)",
        "PELVIS": "Таз",
    }

    def fmt_mm(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "—"
        return f"{v:.1f}"

    def pos_badge(rmse_mm):
        if rmse_mm is None or np.isnan(rmse_mm):
            return ""
        if rmse_mm <= 50.0:
            return "good"
        if rmse_mm <= 80.0:
            return "warn"
        return ""

    for record in data:
        rec_id = record["id"]
        subj = record["subject"]
        n_cycles = record.get("n_cycles", 0)
        metrics = record["metrics"]
        images = record["images"]
        position = record.get("position_metrics", {"per_joint": {}, "global": {}})
        td = record.get("transform_diagnostics", {})
        gd = record.get("gait_diagnostics", {})

        # 1. Таблица метрик
        table_rows = ""
        for ang_key, m in metrics.items():
            cmc_class = "good" if m['cmc'] >= 0.85 else "warn"
            rmse_class = "good" if m['rmse_deg'] <= 5.0 else ("warn" if m['rmse_deg'] <= 10.0 else "")

            table_rows += f"""
            <tr>
                <td><b>{m['name']}</b></td>
                <td><span class="badge {rmse_class}">{m['rmse_deg']:.1f}°</span><br><span style="font-size:0.75rem; color:#64748b;">({m['rmse_ci_lo']:.1f} - {m['rmse_ci_hi']:.1f})</span></td>
                <td><span class="badge {cmc_class}">{m['cmc']:.2f}</span></td>
                <td>{m['icc_2_1']:.2f}</td>
                <td>{m['ba_bias']:+.1f}°</td>
                <td>{m['offset_applied']:+.1f}°</td>
            </tr>
            """

        # --- Позиционная ошибка (мм) ---
        pj = position.get("per_joint", {})
        pglobal = position.get("global", {})
        pos_abs_rows = ""
        pos_rel_rows = ""
        for j in ["LHIP", "RHIP", "LKNE", "RKNE", "LANK", "RANK", "PELVIS"]:
            if j not in pj:
                continue
            pm = pj[j]
            badge = pos_badge(pm.get("rmse_mm"))
            pos_abs_rows += f"""
            <tr>
                <td><b>{JOINT_RU_LOCAL.get(j, j)}</b></td>
                <td><span class="badge {badge}">{fmt_mm(pm.get('rmse_mm'))}</span></td>
                <td>{fmt_mm(pm.get('mae_mm'))}</td>
                <td>{fmt_mm(pm.get('median_mm'))}</td>
                <td>{fmt_mm(pm.get('p95_mm'))}</td>
                <td>{fmt_mm(pm.get('rmse_x_mm'))}</td>
                <td>{fmt_mm(pm.get('rmse_y_mm'))}</td>
                <td>{fmt_mm(pm.get('rmse_z_mm'))}</td>
                <td style='font-size:0.75rem;color:#64748b'>{pm.get('n_samples', 0)}</td>
            </tr>"""
            if "rmse_rel_mm" in pm:
                pos_rel_rows += f"""
                <tr>
                    <td><b>{JOINT_RU_LOCAL.get(j, j)}</b></td>
                    <td>{fmt_mm(pm.get('rmse_rel_mm'))}</td>
                    <td>{fmt_mm(pm.get('mae_rel_mm'))}</td>
                    <td>{fmt_mm(pm.get('median_rel_mm'))}</td>
                    <td>{fmt_mm(pm.get('p95_rel_mm'))}</td>
                </tr>"""

        # Сводка под таблицами
        s_diag_v = td.get("s_diag", float('nan'))
        sw = td.get("static_window_s")
        sw_str = f"[{sw[0]:.1f}; {sw[1]:.1f}] с" if sw else "не найдено"
        position_summary = f"""
            <div style="display:grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; margin-top: 1.5rem; padding: 1rem; background: #f8fafc; border-radius: 6px; font-family: 'Inter', sans-serif; font-size: 0.9rem;">
                <div><b>Глобальная Median (абсолютная):</b><br><span style="color:#16a34a;font-size:1.15rem;font-weight:700;">{fmt_mm(pglobal.get('median_mm'))} мм</span><br><span style="font-size:0.75rem;color:#64748b;">медианная ошибка — устойчивая к выбросам, главная цифра</span></div>
                <div><b>Глобальная RMSE (для справки):</b><br>{fmt_mm(pglobal.get('rmse_mm'))} мм<br><span style="font-size:0.75rem;color:#64748b;">среднеквадр., чувствительна к выбросам ZED</span></div>
                <div><b>Масштабный коэффициент s_diag:</b><br>{s_diag_v:.4f}<br><span style="font-size:0.75rem;color:#64748b;">отношение размеров скелета ZED/Vicon; ≈1.0 — норма</span></div>
                <div><b>Статическое окно совмещения:</b><br>{sw_str}<br><span style="font-size:0.75rem;color:#64748b;">фрагмент стойки, на котором подобран Procrustes</span></div>
            </div>
        """
        skeleton_block = ""
        if "skeleton_anatomy" in images:
            skeleton_block += f"""
            <div class="plot-container" style="margin-top:1.5rem;">
                <img src="{images['skeleton_anatomy']}" alt="Skeleton anatomy">
                <div class="plot-title">Что измеряет Vicon, что измеряет ZED, и как мы их сравниваем</div>
                <div class="plot-desc">
                    <b>1-я панель:</b> «сырой» Vicon Plug-in-Gait Full Body — около 40 маркеров на коже
                    (LFHD/RFHD на голове, LASI/RASI/LPSI/RPSI на тазу, LKNE/LMED по бокам колена,
                    LANK/LMED по бокам голеностопа, LHEE на пятке, LTOE на носке).
                    <b>2-я панель:</b> Vicon после Plug-in-Gait → <b>центры суставов</b> (LHJC/RHJC/LKJC/RKJC/LAJC/RAJC
                    и центр голеностопа = (LANK+LMED)/2). Одна точка на сустав — формат, сопоставимый с ZED.
                    <b>3-я панель:</b> полный скелет ZED 2i BODY_38 — 38 точек нейросети SDK
                    (анатомические центры суставов + позвоночник + лицо + кисти). Кадр ZED локально
                    подогнан по разносу пяток к Vicon-кадру (величина подгонки в заголовке).
                    <b>4-я панель:</b> наложение 7 «метрических» пар + стопа, с подписями расхождения
                    в миллиметрах после жёсткого совмещения (Procrustes без масштаба).
                    Серая плоскость снизу — уровень пола (Z=0). 3/4-ракурс выбран для естественной читаемости позы.
                </div>
            </div>
            """

        position_html = f"""
        <h3 style="color: #0f172a; margin-bottom: 0.5rem; font-family: 'Inter';">II. Позиционная погрешность в миллиметрах / 3D position error after Procrustes</h3>
        <p style="font-family: 'Inter'; font-size: 0.9rem; color: #64748b;">
            Прямое евклидово расстояние между анатомически соответствующими точками ZED ↔ Vicon
            после жёсткого совмещения систем координат (Procrustes без масштаба) на статическом окне.
            Это <b>главная численная метрика валидации</b>: «насколько в среднем ZED-точка отстоит от Vicon-точки в пространстве».
        </p>
        {skeleton_block}
        <h4 style="font-family:'Inter';margin-top:1.5rem;margin-bottom:0.3rem;">Абсолютная ошибка (после жёсткого совмещения / Procrustes)</h4>
        <table>
            <thead><tr>
                <th>Сустав<br><span style='font-weight:400;color:#94a3b8;'>Joint</span></th>
                <th>Среднекв. ошибка / RMSE<br><span style='font-weight:400;color:#94a3b8;'>главная цифра, мм</span></th>
                <th>Средн. абс. ошибка / MAE<br><span style='font-weight:400;color:#94a3b8;'>устойчива к выбросам, мм</span></th>
                <th>Медиана / Median<br><span style='font-weight:400;color:#94a3b8;'>типичная ошибка, мм</span></th>
                <th>95-й перцентиль / p95<br><span style='font-weight:400;color:#94a3b8;'>худший правдоп. случай, мм</span></th>
                <th>СКО по X<br><span style='font-weight:400;color:#94a3b8;'>RMSE-X, мм</span></th>
                <th>СКО по Y<br><span style='font-weight:400;color:#94a3b8;'>RMSE-Y, мм</span></th>
                <th>СКО по Z (вертикаль)<br><span style='font-weight:400;color:#94a3b8;'>RMSE-Z, мм</span></th>
                <th>N кадров<br><span style='font-weight:400;color:#94a3b8;'>число замеров</span></th>
            </tr></thead>
            <tbody>{pos_abs_rows}</tbody>
        </table>
        <p style="font-family:'Inter';font-size:0.82rem;color:#64748b;margin-top:0.4rem;">
            Все значения в миллиметрах. <b>RMSE</b> — среднеквадратичная ошибка (главная цифра, чувствительна к выбросам).
            <b>MAE</b> — средняя абсолютная ошибка (устойчивее к выбросам).
            <b>Median</b> — медиана (типичная ошибка, 50% значений ниже).
            <b>p95</b> — 95-й перцентиль (хуже только в 5% кадров).
            <b>RMSE X / Y / Z</b> — RMSE по отдельной оси: <b>Z</b> — вертикальная, <b>X / Y</b> — горизонтальные.
            <b>N</b> — число кадров, на которых посчитана ошибка.
        </p>
        <h4 style="font-family:'Inter';margin-top:1.8rem;margin-bottom:0.3rem;">Относительная ошибка (после вычитания центра таза / PELVIS)</h4>
        <table>
            <thead><tr>
                <th>Сустав<br><span style='font-weight:400;color:#94a3b8;'>Joint</span></th>
                <th>Среднекв. ошибка / RMSE<br><span style='font-weight:400;color:#94a3b8;'>мм</span></th>
                <th>Средн. абс. ошибка / MAE<br><span style='font-weight:400;color:#94a3b8;'>мм</span></th>
                <th>Медиана / Median<br><span style='font-weight:400;color:#94a3b8;'>мм</span></th>
                <th>95-й перцентиль / p95<br><span style='font-weight:400;color:#94a3b8;'>мм</span></th>
            </tr></thead>
            <tbody>{pos_rel_rows or "<tr><td colspan='5' style='text-align:center;color:#94a3b8;'>—</td></tr>"}</tbody>
        </table>
        <p style="font-family:'Inter';font-size:0.82rem;color:#64748b;margin-top:0.4rem;">
            Та же евклидова ошибка, но координаты каждой точки сначала <b>центрируются на свой PELVIS</b>:
            <code>(ZED − ZED_pelvis) − (Vicon − Vicon_pelvis)</code>.
            Идея — убрать глобальное смещение позы и оценить «структурную» ошибку скелета (длины и углы между костями).
        </p>
        <div style="background:#fff7ed;border-left:4px solid #ea580c;padding:0.9rem 1.2rem;margin-top:1rem;border-radius:0 6px 6px 0;font-family:'Inter';font-size:0.9rem;">
            <b style="color:#9a3412;">Почему относительная ошибка получается БОЛЬШЕ абсолютной?</b>
            <p style="margin:0.4rem 0 0;">
                На первый взгляд должно быть наоборот: «убрали глобальный сдвиг — должна стать меньше». Но здесь иначе по двум причинам:
            </p>
            <ol style="margin:0.4rem 0 0 1.2rem;padding:0;">
                <li><b>Vicon и ZED определяют PELVIS в разных анатомических точках.</b>
                У Vicon PELVIS = midASIS, средняя точка передних маркеров таза LASI/RASI (физически на коже спереди). У ZED PELVIS = внутренний центр массы таза по нейросети (примерно на 5–7 см глубже и выше).
                Когда мы вычитаем эти <i>разные</i> опорные точки, в каждый сустав «просачивается» эта разница тазов как систематический сдвиг — он попадает в относительную ошибку, но компенсируется глобальным сдвигом в абсолютной.</li>
                <li><b>Жёсткий Procrustes частично компенсирует «таз-проблему» в абсолютной ошибке.</b>
                Совмещая 7 пар точек одним поворотом и сдвигом, он выбирает компромисс, минимизирующий общий RMSE — и за счёт этого сглаживает разное определение таза. Относительная ошибка такой компенсации не получает.</li>
            </ol>
            <p style="margin:0.5rem 0 0;">
                Вывод: <b>относительная ошибка отражает разное анатомическое определение точек у Vicon и ZED,</b> а не «структурный шум» скелета. Чтобы её снизить, нужно использовать одинаковое определение PELVIS для обеих систем (например, обоим брать <code>(LHIP+RHIP)/2</code>) или сделать T-pose offset-коррекцию координат. Для научрука главная цифра — <b>абсолютная RMSE</b>.
            </p>
        </div>
        {position_summary}
        """
        if "position_per_joint" in images:
            position_html += f"""
            <div class="plot-container" style="margin-top:1.5rem;">
                <img src="{images['position_per_joint']}" alt="Position bar">
                <div class="plot-title">Среднеквадратичная ошибка (RMSE) по суставам: абсолютная и относительная</div>
                <div class="plot-desc">Зелёный пунктир (40 мм) — сравнительный уровень Caliscope из соседнего исследования (Сучилин 2026). Это не «нормативный порог», а ориентир: если ZED показывает значения близкие к Caliscope, мультикамерная и одиночная RGB-D системы сопоставимы по точности.</div>
            </div>
            """

        # Диагностика HS-источников
        ank = gd.get("ankle_z", {})
        hee = gd.get("heel_z", {})
        chosen = gd.get("chosen_source")

        def hs_row(label, d, is_chosen):
            if not d:
                return f"<tr><td>{label}</td><td colspan='5' style='color:#94a3b8'>нет данных</td></tr>"
            mark = "✓" if is_chosen else "—"
            reason = d.get("reason", "")
            extra = f" <span style='color:#dc2626;font-size:0.8rem'>({reason})</span>" if reason else ""
            return f"""<tr>
                <td>{label}{extra}</td>
                <td>{d.get('amp_m', 0)*1000:.1f} мм</td>
                <td>{d.get('n_raw', 0)}</td>
                <td>{d.get('n_filtered', 0)}</td>
                <td>{d.get('median_dur_s', 0):.2f} с</td>
                <td>{mark}</td>
            </tr>"""

        hs_table = f"""
        <h4 style="font-family:'Inter';margin-top:1.5rem;margin-bottom:0.3rem;">Сравнение источников момента касания пятки / Heel-strike sources</h4>
        <p style="font-family:'Inter';font-size:0.88rem;color:#64748b;margin-top:0;">
            <b>Удар пятки / Heel-strike (HS)</b> — момент касания пяткой пола, начало цикла шага.
            Алгоритм Zeni (J Biomech 2008) ищет локальные минимумы вертикальной координаты по двум разным маркерам:
            центру голеностопа (RANK) и пятке (RHEE). Сравниваем оба сигнала и берём более надёжный.
        </p>
        <table>
            <thead><tr>
                <th>Источник сигнала<br><span style='font-weight:400;color:#94a3b8;'>Source</span></th>
                <th>Амплитуда по Z<br><span style='font-weight:400;color:#94a3b8;'>верт. размах, мм</span></th>
                <th>Найдено циклов (до фильтра)<br><span style='font-weight:400;color:#94a3b8;'>HS raw</span></th>
                <th>Циклов после фильтра<br><span style='font-weight:400;color:#94a3b8;'>HS filtered</span></th>
                <th>Медианная длит. цикла<br><span style='font-weight:400;color:#94a3b8;'>median duration, с</span></th>
                <th>Использован<br><span style='font-weight:400;color:#94a3b8;'>chosen</span></th>
            </tr></thead>
            <tbody>
                {hs_row('Голеностоп / Ankle (RANK Z)', ank, chosen == 'ANK')}
                {hs_row('Пятка / Heel (RHEE Z)', hee, chosen == 'HEE')}
            </tbody>
        </table>
        <p style="font-family:'Inter';font-size:0.82rem;color:#64748b;margin-top:0.4rem;">
            Фильтр валидности цикла: длительность от 0.3 до 1.6 с (физиологический диапазон ходьбы),
            амплитуда вертикальных колебаний сигнала ≥ 5 см (отсечка кадров, где маркер слишком зашумлён или человек стоит).
            Из двух источников выбирается тот, у которого больше прошедших фильтр циклов.
        </p>
        """
            
        # 2. Гониограммы (gait cycles)
        gait_html = ""
        for ang_key in metrics.keys():
            img_key = f"{ang_key}_gait"
            if img_key in images:
                gait_html += f"""
                <div class="plot-container">
                    <img src="{images[img_key]}" alt="Goniogram {ang_key}">
                    <div class="plot-title">{metrics[ang_key]['name']}</div>
                </div>
                """
                
        # 3. Бланд-Альтман
        ba_html = ""
        for ang_key in metrics.keys():
            img_key = f"{ang_key}_ba"
            if img_key in images:
                ba_html += f"""
                <div class="plot-container">
                    <img src="{images[img_key]}" alt="Bland-Altman {ang_key}">
                    <div class="plot-title">{metrics[ang_key]['name']}</div>
                </div>
                """

        # 4. Scatter plots
        scatter_html = ""
        for ang_key in metrics.keys():
            img_key = f"{ang_key}_scatter"
            if img_key in images:
                scatter_html += f"""
                <div class="plot-container">
                    <img src="{images[img_key]}" alt="Scatter {ang_key}">
                    <div class="plot-title">{metrics[ang_key]['name']}</div>
                </div>
                """

        # Блоки графиков (Диагностика)
        diag_html = ""
        if "xcorr" in images:
            diag_html += f"""
            <div class="plot-container">
                <img src="{images["xcorr"]}" alt="Xcorr Sync">
                <div class="plot-title">Кросс-корреляция / xcorr — синхронизация по времени</div>
                <div class="plot-desc">Острый пик говорит об уверенной временной синхронизации Vicon и ZED.</div>
            </div>
            """
        if "boxplot" in images:
            diag_html += f"""
            <div class="plot-container">
                <img src="{images["boxplot"]}" alt="3D Error Boxplot">
                <div class="plot-title">Ошибка 3D-позиционирования суставов / 3D position error per joint, см</div>
                <div class="plot-desc">Распределение евклидова расстояния между точками ZED и Vicon после жёсткого совмещения (Procrustes), в сантиметрах.</div>
            </div>
            """
        if "segments" in images:
            diag_html += f"""
            <div class="plot-container">
                <img src="{images["segments"]}" alt="Segment Lengths">
                <div class="plot-title">Стабильность длин сегментов / segment length stability</div>
                <div class="plot-desc">Длины бедра и голени по обеим системам. Если разброс у ZED больше, чем у Vicon — значит нейросеть BODY_38 «дрожит».</div>
            </div>
            """
        if "pose3d" in images:
            diag_html += f"""
            <div class="plot-container">
                <img src="{images["pose3d"]}" alt="3D Pose">
                <div class="plot-title">Реконструкция 3D-позы в момент t=0 / 3D pose at t=0</div>
                <div class="plot-desc">Визуальная проверка совмещения: после жёсткого Procrustes скелеты Vicon и ZED должны накладываться.</div>
            </div>
            """

        section = f"""
        <div class="section" id="{rec_id}">
            <div class="section-header">
                <h2>Пациент: {subj}</h2>
                <p style="color: var(--text-muted); font-family: 'Inter';">Запись ID: {rec_id} | Распознано циклов шага: <b>{n_cycles}</b></p>
            </div>
            
            <h3 style="color: #0f172a; margin-bottom: 0.5rem; font-family: 'Inter';">I. Кинематика — сводные метрики суставных углов</h3>
            <p style="font-family:'Inter';font-size:0.9rem;color:#64748b;">Сравнение усреднённых по циклу шага гониограмм Vicon и ZED 2i. Метрики посчитаны на нормированных кривых длиной 101 точка (0–100% цикла шага).</p>
            <table>
                <thead>
                    <tr>
                        <th>Сустав<br><span style='font-weight:400;color:#94a3b8;'>Joint</span></th>
                        <th>Среднекв. ошибка / RMSE, °<br><span style='font-weight:400;color:#94a3b8;'>(95% ДИ / CI)</span></th>
                        <th>Коэф. множ. корреляции / CMC<br><span style='font-weight:400;color:#94a3b8;'>сходство формы кривых</span></th>
                        <th>Внутрикл. корреляция / ICC(2,1)<br><span style='font-weight:400;color:#94a3b8;'>надёжность согласия</span></th>
                        <th>Систем. смещение / Bias<br><span style='font-weight:400;color:#94a3b8;'>среднее (ZED − Vicon)</span></th>
                        <th>Коррекция T-позы / T-pose offset<br><span style='font-weight:400;color:#94a3b8;'>постоянный угловой сдвиг</span></th>
                    </tr>
                </thead>
                <tbody>
                    {table_rows}
                </tbody>
            </table>
            <p style="font-family:'Inter';font-size:0.82rem;color:#64748b;margin-top:0.4rem;">
                <b>RMSE</b> — среднеквадратичная ошибка угла (градусы); <b>95% ДИ</b> — доверительный интервал bootstrap по циклам шага.
                <b>CMC</b> — коэффициент множественной корреляции (≥0.95 — отлично, ≥0.85 — хорошо).
                <b>ICC(2,1)</b> — внутриклассовая корреляция, надёжность согласия двух систем.
                <b>Bias</b> — среднее систематическое смещение ZED относительно Vicon.
                <b>Коррекция T-позы</b> — заранее снятый постоянный угловой offset на статическом окне.
            </p>

            <div style="margin-top:3rem;"></div>
            {position_html}

            <h3 style="color: #0f172a; margin-top: 3rem; margin-bottom: 0.5rem; font-family: 'Inter';">III. Гониограммы / Goniograms (нормированный цикл шага)</h3>
            <p style="font-family: 'Inter'; font-size: 0.9rem; color: #64748b;">
                <b>Гониограмма</b> — график «угол сустава vs % цикла шага», усреднённый по нескольким циклам.
                Зелёная сплошная — Vicon (эталон), синий пунктир — ZED 2i.
                В заголовке каждой картинки: RMSE — среднеквадратичная ошибка между двумя кривыми, CMC — коэффициент сходства формы (см. глоссарий).
            </p>
            <div class="grid-2">
                {gait_html}
            </div>

            <h3 style="color: #0f172a; margin-top: 3rem; margin-bottom: 0.5rem; font-family: 'Inter';">IV. Оценка согласия / Agreement: Бланд-Альтман и диаграмма рассеяния (Bland-Altman & Scatter)</h3>
            <p style="font-family: 'Inter'; font-size: 0.9rem; color: #64748b;">
                <b>Bland-Altman (Бланд-Альтман)</b> — стандартный медицинский метод сравнения двух измерительных систем.
                По оси X — среднее двух систем, по Y — их разность (ZED − Vicon). Красная линия — Bias (систематическое смещение),
                пунктирные ±1.96σ — 95% пределы согласия (Limits of Agreement): в этом коридоре должны лежать 95% разностей.
                <br>
                <b>Диаграмма рассеяния</b> (Scatter) — точечный график «Vicon vs ZED». Чёрная пунктирная линия y = x — идеальное совпадение.
                Чем ближе облако к этой линии, тем лучше.
            </p>
            <div class="grid-2">
                {ba_html}
            </div>
            <div class="grid-2" style="margin-top: 2rem;">
                {scatter_html}
            </div>

            <h3 style="color: #0f172a; margin-top: 3rem; margin-bottom: 0.5rem; font-family: 'Inter';">V. Диагностика методологии / Methodology diagnostics</h3>
            <p style="font-family: 'Inter'; font-size: 0.9rem; color: #64748b;">
                Проверки надёжности обработки: качество синхронизации (кросс-корреляция),
                стабильность длин сегментов (бедро/голень) — насколько ZED удерживает физически постоянные длины костей,
                реконструкция 3D-позы в ключевом кадре, сопоставление двух источников момента heel-strike.
            </p>
            <div class="grid-2">
                {diag_html}
            </div>
            {hs_table}
        </div>
        """
        content += section

    final_html = HTML_TEMPLATE.format(
        date=datetime.now().strftime("%Y-%m-%d %H:%M"),
        count=len(data),
        content=content
    )
    
    with open(OUTPUT_HTML, "w", encoding="utf-8") as f:
        f.write(final_html)
        
    print(f"Отчет успешно сгенерирован: {OUTPUT_HTML}")

if __name__ == "__main__":
    generate_report()
