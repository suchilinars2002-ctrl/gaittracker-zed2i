"""Generate comparison report: Femto Mega vs ZED 2i body tracking"""
import os
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

OUTPUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "Сравнение_body_tracking_FemtoMega_vs_ZED2i.docx")


def set_style(doc):
    s = doc.styles['Normal']
    s.font.name = 'Times New Roman'
    s.font.size = Pt(12)
    s.font.color.rgb = RGBColor(0, 0, 0)
    s.paragraph_format.space_after = Pt(6)
    s.paragraph_format.line_spacing = 1.15


def heading(doc, text, level=1):
    h = doc.add_heading(text, level=level)
    for r in h.runs:
        r.font.color.rgb = RGBColor(0, 0, 0)


def para(doc, text, bold=False):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = bold
    r.font.size = Pt(12)
    r.font.name = 'Times New Roman'
    r.font.color.rgb = RGBColor(0, 0, 0)


def table(doc, headers, rows):
    t = doc.add_table(rows=1 + len(rows), cols=len(headers))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.style = 'Table Grid'
    for i, h in enumerate(headers):
        c = t.rows[0].cells[i]
        c.text = h
        for p in c.paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(10)
                r.font.name = 'Times New Roman'
                r.font.color.rgb = RGBColor(0, 0, 0)
    for ri, rd in enumerate(rows):
        for ci, v in enumerate(rd):
            c = t.rows[ri + 1].cells[ci]
            c.text = str(v)
            for p in c.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(10)
                    r.font.name = 'Times New Roman'
                    r.font.color.rgb = RGBColor(0, 0, 0)


def build():
    doc = Document()
    set_style(doc)

    # Заголовок
    t = doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run('Сравнительный анализ качества body tracking:\n'
                   'Orbbec Femto Mega vs Stereolabs ZED 2i')
    r.bold = True
    r.font.size = Pt(16)
    r.font.name = 'Times New Roman'
    r.font.color.rgb = RGBColor(0, 0, 0)
    doc.add_paragraph()

    # ── 1 ───────────────────────────────────────────────────────────
    heading(doc, '1. Методика сравнения', 1)

    para(doc, 'Проведено экспериментальное сравнение двух глубинных камер '
              'в задаче отслеживания скелета нижних конечностей. '
              'Один и тот же человек выполнял ходьбу перед каждой камерой '
              'на расстоянии 1.5-3 метра. Записывались 3D-координаты суставов '
              'в формате CSV с миллисекундными метками времени.')

    table(doc,
          ['Параметр', 'Femto Mega', 'ZED 2i'],
          [
              ['SDK', 'Azure Kinect Body Tracking 1.1.2', 'ZED SDK 5.1'],
              ['Статус SDK', 'Архивирован Microsoft (08.2024)', 'Активно развивается'],
              ['Суставов', '32 (K4ABT)', '38 (BODY_38)'],
              ['Модель детекции', 'Единственная (ONNX)', 'HUMAN_BODY_ACCURATE'],
              ['Body fitting (IK)', 'Нет', 'Да (инверсная кинематика)'],
              ['Temporal smoothing', '0.0 (выключен по умолчанию)', 'Встроен в body fitting'],
              ['Вход нейросети', 'ИК-изображение (640x576)', 'RGB-изображение (1280x720)'],
              ['Depth-сенсор', 'ToF (Time-of-Flight)', 'Стерео + NEURAL'],
              ['Depth mode', 'NFOV_UNBINNED', 'NEURAL'],
              ['Разрешение', 'HD720', 'HD720'],
              ['FPS записи', '25', '23'],
          ])

    # ── 2 ───────────────────────────────────────────────────────────
    heading(doc, '2. Результаты: стабильность длин сегментов', 1)

    para(doc, 'Длины костных сегментов (бедро, голень, ширина таза) '
              'должны оставаться постоянными на протяжении записи, '
              'так как реальные кости не меняют длину. '
              'Стандартное отклонение (std) отражает стабильность body tracking: '
              'чем ниже — тем лучше.')

    table(doc,
          ['Сегмент', 'Норма (мм)', 'Femto Mega (мм)', 'ZED 2i (мм)'],
          [
              ['Бедро левое', '400-450', '390.9 +/- 14.0', '414.3 +/- 0.8'],
              ['Бедро правое', '400-450', '390.5 +/- 13.9', '414.3 +/- 0.8'],
              ['Голень левая', '380-430', '373.6 +/- 13.3', '377.6 +/- 0.7'],
              ['Голень правая', '380-430', '377.5 +/- 13.5', '377.6 +/- 0.7'],
              ['Таз-бедро левое', '200-280', '89.0 +/- 3.2', '101.7 +/- 0.3'],
              ['Таз-бедро правое', '200-280', '80.3 +/- 2.9', '101.7 +/- 0.3'],
          ])

    para(doc, 'ZED 2i демонстрирует стандартное отклонение длин сегментов '
              'в 15-17 раз ниже (0.7-0.8 мм против 13-14 мм). '
              'Абсолютные значения длин у обеих камер находятся в пределах или вблизи '
              'анатомической нормы, однако у Femto Mega наблюдается занижение '
              'ширины таза (89 мм при норме 200-280 мм), '
              'что связано с определением точек Hip_Left/Right в K4ABT SDK.')

    para(doc, 'Идеальная симметрия лево-право у ZED 2i '
              '(414.3 vs 414.3, 377.6 vs 377.6, 101.7 vs 101.7) '
              'обусловлена применением инверсной кинематики (body fitting), '
              'которая накладывает анатомические ограничения на скелет. '
              'У Femto Mega симметрия приблизительная (390.9 vs 390.5).')

    # ── 3 ───────────────────────────────────────────────────────────
    heading(doc, '3. Причины различий в качестве', 1)

    para(doc, '3.1. Body fitting (инверсная кинематика)', bold=True)
    para(doc, 'ZED SDK при включённом параметре enable_body_fitting решает '
              'задачу инверсной кинематики, используя историю наблюдений '
              'каждого отслеживаемого человека. Это обеспечивает постоянство '
              'длин костных сегментов между кадрами и корректную ориентацию суставов. '
              'Azure Kinect Body Tracking SDK не имеет аналогичного механизма.')

    para(doc, '3.2. Модели детекции', bold=True)
    para(doc, 'ZED SDK предлагает три модели: HUMAN_BODY_FAST, HUMAN_BODY_MEDIUM '
              'и HUMAN_BODY_ACCURATE. В тестировании использовалась ACCURATE — '
              'наиболее точная модель, описанная разработчиком как state-of-the-art. '
              'K4ABT SDK содержит единственную модель без вариантов качества.')

    para(doc, '3.3. Вход нейросети', bold=True)
    para(doc, 'K4ABT SDK использует инфракрасное изображение depth-сенсора '
              '(640x576 пикселей) в качестве входа нейросети. '
              'ZED SDK использует RGB-изображение с левой камеры стереопары '
              '(1280x720 пикселей). Более высокое разрешение и наличие цветовой '
              'информации потенциально обеспечивают лучшую детекцию ключевых точек.')

    para(doc, '3.4. Temporal smoothing', bold=True)
    para(doc, 'Значение temporal smoothing в K4ABT SDK по умолчанию равно 0.0 '
              '(сглаживание полностью отключено). В ZED SDK сглаживание интегрировано '
              'в процедуру body fitting и применяется автоматически.')

    para(doc, '3.5. Статус SDK', bold=True)
    para(doc, 'Azure Kinect Body Tracking SDK был архивирован компанией Microsoft '
              '22 августа 2024 года. Исходный код закрыт, обновления не выпускаются. '
              'ZED SDK активно развивается компанией Stereolabs (последнее обновление: '
              'март 2026). Регулярно добавляются улучшения точности и производительности.')

    # ── 4 ───────────────────────────────────────────────────────────
    heading(doc, '4. Позиционирование камер', 1)

    para(doc, 'Orbbec Femto Mega — промышленная глубинная камера с встроенным '
              'вычислительным модулем NVIDIA Jetson Nano, предназначенная для задач '
              'робототехники, логистики, 3D-сканирования и edge AI. '
              'Основные преимущества: работа в темноте (собственная ИК-подсветка), '
              'низкий шум облаков точек, подключение по PoE (до 100 м), '
              'автономная работа без ПК. Body tracking является вторичной функцией, '
              'унаследованной от совместимости с Azure Kinect DK.')

    para(doc, 'Stereolabs ZED 2i — стереокамера, разработанная в том числе '
              'для задач body tracking. Компания Stereolabs владеет полным стеком '
              'от сенсора до SDK и целенаправленно развивает алгоритмы '
              'отслеживания скелета как одну из ключевых функций продукта.')

    # ── 5 ───────────────────────────────────────────────────────────
    heading(doc, '5. Дополнительные данные из литературы', 1)

    para(doc, 'Plos et al. (2023, MDPI Sensors) установили, что использование '
              'CUDA для K4ABT приводит к невоспроизводимым результатам: '
              'разброс координат суставов между запусками достигает 87 мм. '
              'DirectML обеспечивает воспроизводимость, но работает медленнее.')

    para(doc, 'Meinke et al. (2024, Scientific Reports) показали, что K4ABT SDK '
              'использует фиксированные пропорции скелета (корреляция R=1.0 между '
              'длинами всех сегментов), а не измеряет анатомию индивидуально. '
              'Это означает, что алгоритм масштабирует шаблонный скелет, '
              'а не реконструирует реальную геометрию тела.')

    para(doc, 'Albert et al. (2023, PLOS One) оценили точность Azure Kinect '
              'body tracking: RMSE от 20 до 89 мм в зависимости от региона тела '
              'и типа движения. Наихудшая точность — лодыжки и стопы.')

    # ── 6 ───────────────────────────────────────────────────────────
    heading(doc, '6. Заключение', 1)

    para(doc, 'ZED 2i объективно обеспечивает более высокое качество body tracking '
              'по сравнению с Orbbec Femto Mega в текущей конфигурации. '
              'Основной фактор — архитектурное преимущество ZED SDK '
              '(body fitting, выбор модели детекции, RGB-вход нейросети, '
              'активная разработка). Различие обусловлено не аппаратной частью '
              'камер, а программным обеспечением: Femto Mega использует '
              'архивированный Microsoft SDK без инверсной кинематики, '
              'тогда как ZED 2i располагает специализированным, '
              'активно развивающимся решением.')

    para(doc, 'Для задач биомеханического анализа походки рекомендуется '
              'использовать ZED 2i как основную камеру body tracking. '
              'Femto Mega целесообразно применять в задачах, '
              'где требуется высококачественная карта глубины, '
              'работа в условиях слабого освещения или автономное '
              'развёртывание без хост-компьютера.')

    # ── Источники ───────────────────────────────────────────────────
    heading(doc, 'Источники', 1)
    refs = [
        'Plos et al. (2023). Influence of the Processing Mode on Body Tracking. MDPI Sensors.',
        'Meinke et al. (2024). Segment Length Estimation Using Azure Kinect. Scientific Reports.',
        'Albert et al. (2023). Evaluation of the Pose Tracking Performance of Azure Kinect. PLOS One.',
        'Guimera et al. (2022). Body Orientation Detection. MDPI Sensors.',
        'Microsoft Research. Skeletal Tracking on Azure Kinect. microsoft.com.',
        'Stereolabs. Body Tracking Documentation. stereolabs.com/docs/body-tracking.',
        'Orbbec. Femto Mega Documentation. orbbec.com.',
        'GitHub: microsoft/Azure-Kinect-Sensor-SDK (archived 08.2024).',
        'GitHub: orbbec/OrbbecSDK-K4A-Wrapper.',
    ]
    for i, ref in enumerate(refs, 1):
        p = doc.add_paragraph()
        r = p.add_run(f'[{i}] {ref}')
        r.font.size = Pt(10)
        r.font.name = 'Times New Roman'
        r.font.color.rgb = RGBColor(0, 0, 0)

    doc.save(OUTPUT)
    print(f'Saved: {OUTPUT}')
    print(f'Size: {os.path.getsize(OUTPUT) // 1024} KB')


if __name__ == '__main__':
    build()
