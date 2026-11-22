import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import express, { NextFunction, Request, Response } from "express";
import multer from "multer";
import sharp from "sharp";
import { ObjectDetector } from "./detector.js";

const BASE_DIR = process.cwd();
const MODELS_DIR = path.join(BASE_DIR, "models");
const RESULTS_DIR = path.join(BASE_DIR, "results");
const STATIC_DIR = path.join(BASE_DIR, "static");
const TEMPLATES_DIR = path.join(BASE_DIR, "templates");

for (const dir of [RESULTS_DIR, STATIC_DIR, TEMPLATES_DIR]) {
  fs.mkdirSync(dir, { recursive: true });
}

const MAX_IMAGE_BYTES = 10 * 1024 * 1024; // 10 MB
const MAX_IMAGE_PIXELS = 40_000_000; // 40 MP
const ALLOWED_MODES = new Set(["auto", "classique", "dnn"]);
const ALLOWED_MIMES = new Set([
  "image/jpeg",
  "image/jpg",
  "image/png",
  "image/webp",
  "image/bmp",
  "image/x-ms-bmp",
]);

const PORT = Number(process.env.PORT || 3000);
const HOST = "0.0.0.0";

const app = express();
const detector = new ObjectDetector(MODELS_DIR);

// In-memory fallback map for saved images in ephemeral environments
const savedImagesMemory = new Map<string, Buffer>();

const upload = multer({
  storage: multer.memoryStorage(),
  limits: {
    fileSize: MAX_IMAGE_BYTES,
  },
});

app.use((req: Request, res: Response, next: NextFunction) => {
  const origin = req.headers.origin;
  if (origin && /^https?:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/i.test(origin)) {
    res.setHeader("Access-Control-Allow-Origin", origin);
    res.setHeader("Access-Control-Allow-Methods", "GET, POST");
    res.setHeader("Access-Control-Allow-Headers", "*");
  }
  if (req.method === "OPTIONS") {
    res.status(204).end();
    return;
  }
  next();
});

app.use("/static", express.static(STATIC_DIR));
app.use("/results", (req: Request, res: Response, next: NextFunction) => {
  const safeName = path.basename(req.path);
  const memBuf = savedImagesMemory.get(safeName);
  if (memBuf) {
    res.type("image/png").send(memBuf);
    return;
  }
  next();
}, express.static(RESULTS_DIR));

function normalizeMode(rawMode: unknown): string {
  const value = (typeof rawMode === "string" ? rawMode : "auto").trim().toLowerCase() || "auto";
  if (!ALLOWED_MODES.has(value)) {
    throw Object.assign(
      new Error(`Mode inconnu '${value}'. Valeurs acceptées : auto, classique, dnn.`),
      { status: 400 }
    );
  }
  return value;
}

function validateImageMime(file: Express.Multer.File | undefined): Express.Multer.File {
  if (!file || !file.buffer || file.buffer.length === 0) {
    throw Object.assign(new Error("Fichier vide ou manquant."), { status: 400 });
  }
  const mime = (file.mimetype || "").split(";")[0].trim().toLowerCase();
  if (!ALLOWED_MIMES.has(mime)) {
    throw Object.assign(
      new Error("Format non pris en charge. Utilisez une image JPG, JPEG, PNG, WebP ou BMP."),
      { status: 400 }
    );
  }
  return file;
}

async function validateImageBuffer(buffer: Buffer): Promise<{ width: number; height: number }> {
  if (buffer.length > MAX_IMAGE_BYTES) {
    throw Object.assign(new Error("Image trop grande (max 10 Mo)."), { status: 413 });
  }
  const meta = await sharp(buffer, { limitInputPixels: MAX_IMAGE_PIXELS })
    .metadata()
    .catch(() => null);
  if (!meta) {
    throw Object.assign(
      new Error("Impossible de décoder l'image. Formats acceptés : JPG, JPEG, PNG, WebP, BMP."),
      { status: 400 }
    );
  }
  const width = meta.width ?? 0;
  const height = meta.height ?? 0;
  if (!width || !height) {
    throw Object.assign(new Error("Dimensions d'image invalides."), { status: 400 });
  }
  if (width * height > MAX_IMAGE_PIXELS) {
    throw Object.assign(
      new Error(
        `Image trop grande (${width}×${height}). Maximum : ${MAX_IMAGE_PIXELS / 1_000_000} mégapixels.`
      ),
      { status: 413 }
    );
  }
  return { width, height };
}

app.get("/", (_req: Request, res: Response) => {
  res.sendFile(path.join(TEMPLATES_DIR, "index.html"));
});

app.post("/api/detect", upload.single("file"), async (req: Request, res: Response) => {
  try {
    const requestedMode = normalizeMode(req.body?.mode);
    const file = validateImageMime(req.file);

    const rawConf = req.body?.confidence ?? "0.5";
    const confidence = Number(rawConf);
    if (Number.isNaN(confidence) || confidence < 0 || confidence > 1) {
      res.status(400).json({ detail: "Le seuil de confiance doit être compris entre 0 et 1." });
      return;
    }

    await validateImageBuffer(file.buffer);

    const result = await detector.detect(file.buffer, requestedMode, confidence);
    const info = detector.getModelInfo();

    const detectionsList = result.detections.map((det) => ({
      id: det.id,
      label: det.type,
      score: det.score,
      score_kind: det.score_kind,
      score_text: det.score_text,
      box: det.box,
      color: det.color,
    }));

    res.json({
      success: true,
      count: detectionsList.length,
      messages: detectionsList.map((d) => `${d.label} - ${d.score_text}`),
      detections: detectionsList,
      mode: result.modeUsed,
      mode_label:
        result.modeUsed === "dnn"
          ? "Deep Learning (SSD MobileNet V2)"
          : "OpenCV classique (Haar Cascades)",
      model_name:
        result.modeUsed === "dnn"
          ? info.dnn_model
          : "Haar Cascades (Visages + Yeux)",
      threshold: confidence,
      threshold_applied: result.modeUsed === "dnn",
      score_policy: info.score_policy,
      elapsed_ms: result.elapsedMs,
      image: "data:image/png;base64," + result.annotatedPng.toString("base64"),
      width: result.width,
      height: result.height,
    });
  } catch (err) {
    const error = err as Error & { status?: number };
    const status = error.status || 400;
    res.status(status).json({ detail: error.message || "Erreur lors de la détection." });
  }
});

app.post("/api/save", upload.single("file"), async (req: Request, res: Response) => {
  try {
    const file = validateImageMime(req.file);
    await validateImageBuffer(file.buffer);
    const pngBuffer = await sharp(file.buffer).rotate().png().toBuffer();

    const filename = `result_${crypto.randomBytes(6).toString("hex")}.png`;
    const filepath = path.join(RESULTS_DIR, filename);

    savedImagesMemory.set(filename, pngBuffer);
    try {
      await fs.promises.writeFile(filepath, pngBuffer);
    } catch {
      // In-memory map serves the file even if disk write fails
    }

    res.json({
      success: true,
      filename,
      url: `/results/${filename}`,
    });
  } catch (err) {
    const error = err as Error & { status?: number };
    const status = error.status || 400;
    res.status(status).json({ detail: error.message || "Échec de l'enregistrement." });
  }
});

app.get("/api/model-info", async (_req: Request, res: Response) => {
  await detector.ensureDnnReady();
  const info = detector.getModelInfo();
  res.json({
    ...info,
    model: info.mode_label,
    type: info.dnn_available
      ? "Deep Learning (SSD MobileNet V2 / COCO)"
      : "Détection classique OpenCV",
    detectors: {
      classique: "Haar Cascades (visages, yeux)",
      deep_learning: "SSD MobileNet V2 - 80 classes COCO",
    },
    note:
      "Les scores DNN sont des probabilités réelles. " +
      "Les cascades Haar ne fournissent aucun score calibré.",
  });
});

app.get("/api/health", (_req: Request, res: Response) => {
  const info = detector.getModelInfo();
  res.json({
    status: "ok",
    version: "3.0.0",
    mode: info.mode,
    dnn_available: info.dnn_available,
    models_loaded: info.total_models,
    opencv: detector.opencvVersion,
  });
});

app.use((err: unknown, _req: Request, res: Response, _next: NextFunction) => {
  if (err instanceof multer.MulterError && err.code === "LIMIT_FILE_SIZE") {
    res.status(413).json({ detail: "Image trop grande (max 10 Mo)." });
    return;
  }
  const msg = err instanceof Error ? err.message : "Erreur interne du serveur.";
  res.status(500).json({ detail: msg });
});

app.listen(PORT, HOST, () => {
  console.log(`RobotVision AI server running at http://${HOST}:${PORT}`);
});
