import shutil
import threading
import uuid
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from src.frame_pipeline import FramePipeline
from src.pipeline import CropPipeline
from src.zones import _model as load_zones_model

from .db import HistoryDB

MAX_SIDE = 1600
COLORS = {
    "ok": (46, 160, 67),
    "review": (230, 170, 0),
    "defect": (215, 40, 40),
    "skipped": (130, 130, 130),
}
TAGS = {"ok": "OK", "review": "REVIEW", "defect": "DEFECT", "skipped": "SKIP"}
VERDICT_RU = {
    "ok": "ОК",
    "review": "Проверить",
    "defect": "Брак",
    "skipped": "Пропущено (у края кадра)",
}
REASON_RU = {
    "touches_edge": "Этикетка у края кадра",
    "anomaly_not_checked": "Печать не проверена: для семейства нет модели",
    "anomaly_threshold_unvalidated": "Порог печати для семейства не проверен на браке, проверьте вручную",
    "anomaly_over_unvalidated_threshold": "Печать вне порога; порог для семейства не проверен на браке",
    "ocr_lot_zone_not_detected": "Зона лота не найдена",
    "ocr_expiry_zone_not_detected": "Зона срока не найдена",
    "ocr_lot_unselected_large_component": "Лот: неоднозначное чтение",
    "ocr_expiry_text_requires_review": "Срок: текст требует проверки",
}


def _font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


class AnalysisService:
    def __init__(self, cfg):
        self.cfg = cfg
        self.outputs = Path(cfg["paths"]["outputs_dir"]) / "checks"
        self.outputs.mkdir(parents=True, exist_ok=True)
        self.db = HistoryDB(cfg["paths"]["db_path"])
        seed = cfg["pipeline"]["seed"]
        device = cfg["pipeline"]["device"]
        det, clf, pad = cfg["detector"], cfg["classifier"], cfg["anomaly"]
        self.pipeline = FramePipeline(
            seed=seed,
            device=device,
            detector_weights=det["weights"],
            conf=det["conf_threshold"],
            imgsz=det["imgsz"],
            classifier_weights=clf["weights"],
            padim_summary=pad["summary"],
            padim_checkpoints=pad["checkpoints_dir"],
        )
        self.pipeline.crop_pipeline = CropPipeline(
            seed=seed, device=device, **self.pipeline.crop_kwargs
        )
        load_zones_model()
        self.lock = threading.Lock()

    def analyze(self, image_path, source_name=None):
        src = Path(image_path)
        check_id = uuid.uuid4().hex[:12]
        base = self.outputs / check_id
        base.mkdir(parents=True)
        image_copy = base / ("input" + (src.suffix.lower() or ".jpg"))
        shutil.copyfile(src, image_copy)
        with self.lock:
            result = self.pipeline.predict(image_copy, base / "run")
        result["id"] = check_id
        annotated = self.annotate(
            image_copy, result["labels"], base / "annotated.jpg",
            max_side=self.cfg["display"]["max_side"],
        )
        result["annotated_path"] = str(annotated)
        keep = self.cfg["history"]["keep_images"]
        if not keep:
            image_copy.unlink(missing_ok=True)
            shutil.rmtree(base / "run", ignore_errors=True)
        self.db.add_check(check_id, source_name or src.name,
                          image_copy if keep else None, result)
        return result

    @staticmethod
    def annotate(image_path, labels, out_path, max_side=MAX_SIDE):
        with Image.open(image_path) as im:
            image = im.convert("RGB")
        scale = min(1.0, max_side / max(image.size))
        if scale < 1.0:
            image = image.resize((round(image.width * scale), round(image.height * scale)))
        draw = ImageDraw.Draw(image)
        side = max(image.size)
        width = max(2, round(side / 300))
        font = _font(max(14, round(side / 50)))
        for item in labels:
            verdict = item["verdict"]["verdict"]
            x1, y1, x2, y2 = (v * scale for v in item["box_xyxy"])
            color = COLORS[verdict]
            draw.rectangle((x1, y1, x2, y2), outline=color, width=width)
            text = f"#{item['crop_id']} {TAGS[verdict]}"
            w, h = draw.textbbox((0, 0), text, font=font)[2:]
            ty = y1 - h - 8 if y1 - h - 8 >= 0 else y1
            draw.rectangle((x1, ty, x1 + w + 8, ty + h + 6), fill=color)
            draw.text((x1 + 4, ty + 1), text, fill=(255, 255, 255), font=font)
        out_path = Path(out_path)
        image.save(out_path, quality=90)
        return out_path

    @staticmethod
    def rows(result):
        rows = []
        for item in result["labels"]:
            insp = item.get("inspection") or {}
            fields = (insp.get("ocr") or {}).get("fields", {})
            anomaly = insp.get("anomaly") or {}
            codes = (insp.get("barcode") or {}).get("barcodes") or []
            verdict = item["verdict"]
            name = fields.get("name", {})
            score, thr = anomaly.get("raw_score"), anomaly.get("threshold")
            checked = anomaly.get("status") == "checked" and score is not None
            rows.append({
                "№": item["crop_id"],
                "Семейство": insp.get("predicted_family", "—"),
                "Вердикт": VERDICT_RU.get(verdict["verdict"], verdict["verdict"]),
                "Название": name.get("matched_name") or name.get("text", "").strip() or "—",
                "Лот": fields.get("lot", {}).get("text") or "—",
                "Срок": fields.get("expiry", {}).get("text") or "—",
                "Штрих-код": codes[0]["text"] if codes else "—",
                "PaDiM": f"{score:.1f} / {thr:.1f}" if checked else "—",
                "Причины": "; ".join(REASON_RU.get(r, r) for r in verdict.get("reasons", [])),
            })
        return rows
