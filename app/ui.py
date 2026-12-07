import json
from pathlib import Path

import gradio as gr

from .service import REASON_RU, VERDICT_RU

TABLE_HEADERS = ["№", "Семейство", "Вердикт", "Название", "Лот", "Срок",
                 "Штрих-код", "PaDiM", "Причины"]
HISTORY_HEADERS = ["Время", "Файл", "Вердикт", "Этикеток", "Причины", "ID"]
BANNER = {
    "ok": ("ОК", "#2ea043"),
    "review": ("ПРОВЕРИТЬ ВРУЧНУЮ", "#d4a000"),
    "defect": ("БРАК", "#d72828"),
}
VERDICT_CHOICES = [("ОК", "ok"), ("Проверить", "review"), ("Брак", "defect")]
DECISIONS = ["Подтвердить", "Вердикт неверный"]


def _banner(result):
    text, color = BANNER[result["verdict"]]
    labels = result["labels"]
    checked = [x for x in labels if x["verdict"]["verdict"] != "skipped"]
    hint = ""
    if not labels:
        hint = "Этикетки на фото не найдены."
    elif not checked:
        hint = ("Ни одна этикетка не проверена: все у края кадра. "
                "Переснимите так, чтобы этикетка была в кадре целиком.")
    html = (f'<span style="padding:4px 14px;border-radius:6px;background:{color};'
            f'color:white;font-size:16px;font-weight:600">{text}</span>')
    if hint:
        html += f'<span style="margin-left:12px;font-size:13px">{hint}</span>'
    return html


def _table(service, result):
    return [[row[h] for h in TABLE_HEADERS] for row in service.rows(result)]


def build_ui(get_service):
    def run_check(image_path):
        if not image_path:
            raise gr.Error("Загрузите фото")
        service = get_service()
        result = service.analyze(image_path)
        choices = [
            (f"#{item['crop_id']} — {VERDICT_RU.get(item['verdict']['verdict'], '')}", i)
            for i, item in enumerate(result["labels"])
        ]
        value = choices[0][1] if choices else None
        return (result["annotated_path"], _banner(result), _table(service, result),
                result["id"], gr.update(choices=choices, value=value), "")

    def save_feedback(check_id, label_index, decision, correct, comment):
        if not check_id:
            raise gr.Error("Сначала выполните проверку")
        if label_index is None:
            raise gr.Error("Выберите этикетку")
        wrong = decision == DECISIONS[1]
        try:
            get_service().db.add_feedback(
                check_id, int(label_index), "wrong" if wrong else "confirmed",
                correct if wrong else None, comment)
        except ValueError as exc:
            raise gr.Error(str(exc))
        return "Отметка сохранена"

    def toggle_correct(decision):
        return gr.update(visible=decision == DECISIONS[1])

    def load_history(verdict):
        items = get_service().db.list_checks(verdict=verdict or None, limit=200)
        rows = []
        for it in items:
            reasons = "; ".join(REASON_RU.get(r, r) for r in json.loads(it["reasons_json"]))
            rows.append([it["created_at"][:19].replace("T", " "), it["source_name"],
                         VERDICT_RU.get(it["verdict"], it["verdict"]),
                         it["n_labels"], reasons, it["id"]])
        return rows

    def open_check(table, evt: gr.SelectData):
        service = get_service()
        check_id = str(table.iloc[evt.index[0]]["ID"])
        check = service.db.get_check(check_id)
        if check is None:
            raise gr.Error("Проверка не найдена")
        result = check["result"]
        path = Path(result.get("annotated_path", ""))
        image = str(path) if path.is_file() else None
        feedback = service.db.get_feedback(check_id)
        if feedback:
            lines = [f"- этикетка {f['label_index']}: {f['operator_decision']}"
                     + (f" → {f['correct_verdict']}" if f["correct_verdict"] else "")
                     + (f" ({f['comment']})" if f["comment"] else "")
                     for f in feedback]
            fb_text = "\n".join(lines)
        else:
            fb_text = "Отметок нет"
        return image, _banner(result), _table(service, result), fb_text

    with gr.Blocks(title="VectorBest — контроль этикеток") as demo:
        gr.Markdown("# VectorBest — контроль качества этикеток")
        with gr.Tabs():
            with gr.Tab("Фото"):
                banner = gr.HTML()
                with gr.Row(equal_height=True):
                    upload = gr.Image(type="filepath", label="Фото", height=380)
                    annotated = gr.Image(label="Результат", interactive=False, height=380)
                run_btn = gr.Button("Проверить", variant="primary")
                table = gr.Dataframe(headers=TABLE_HEADERS, interactive=False, wrap=True)
                check_id = gr.State("")
                with gr.Accordion("Отметка оператора", open=False):
                    with gr.Row():
                        label_select = gr.Dropdown(label="Этикетка", choices=[])
                        decision = gr.Radio(DECISIONS, value=DECISIONS[0], label="Решение")
                        correct = gr.Dropdown(VERDICT_CHOICES, value="ok",
                                              label="Правильный вердикт", visible=False)
                    comment = gr.Textbox(label="Комментарий")
                    save_btn = gr.Button("Сохранить отметку")
                    status = gr.Textbox(label="Статус", interactive=False)

                run_btn.click(run_check, [upload],
                              [annotated, banner, table, check_id, label_select, status])
                decision.change(toggle_correct, [decision], [correct])
                save_btn.click(save_feedback,
                               [check_id, label_select, decision, correct, comment], [status])

            with gr.Tab("История"):
                with gr.Row():
                    hist_filter = gr.Dropdown([("Все", "")] + VERDICT_CHOICES, value="",
                                              label="Фильтр по вердикту")
                    refresh = gr.Button("Обновить")
                history = gr.Dataframe(headers=HISTORY_HEADERS, interactive=False, wrap=True)
                hist_banner = gr.HTML()
                with gr.Row(equal_height=True):
                    hist_image = gr.Image(label="Кадр", interactive=False, height=380)
                    hist_table = gr.Dataframe(headers=TABLE_HEADERS, interactive=False, wrap=True)
                hist_feedback = gr.Markdown()

                refresh.click(load_history, [hist_filter], [history])
                hist_filter.change(load_history, [hist_filter], [history])
                history.select(open_check, [history],
                               [hist_image, hist_banner, hist_table, hist_feedback])
                demo.load(load_history, [hist_filter], [history])
    return demo
