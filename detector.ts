import fs from "node:fs";
import path from "node:path";
import sharp from "sharp";
import * as tf from "@tensorflow/tfjs";
import cocoSsd from "@tensorflow-models/coco-ssd";
import cvModule from "@techstark/opencv-js";

export interface DetectionItem {
  id: number;
  type: string;
  score: number | null;
  score_kind: "probability" | "svm_score" | null;
  score_text: string;
  box: [number, number, number, number];
  color: [number, number, number];
}

export interface ModelStatusItem {
  id: string;
  name: string;
  family: string;
  loaded: boolean;
  classes: number;
  file: string;
  note: string;
}

export const COCO_FR: Record<string, string> = {
  person: "Personne",
  bicycle: "Vélo",
  car: "Voiture",
  motorcycle: "Moto",
  airplane: "Avion",
  bus: "Bus",
  train: "Train",
  truck: "Camion",
  boat: "Bateau",
  "traffic light": "Feu de circulation",
  "fire hydrant": "Borne incendie",
  "stop sign": "Panneau STOP",
  "parking meter": "Parcmètre",
  bench: "Banc",
  bird: "Oiseau",
  cat: "Chat",
  dog: "Chien",
  horse: "Cheval",
  sheep: "Mouton",
  cow: "Vache",
  elephant: "Éléphant",
  bear: "Ours",
  zebra: "Zèbre",
  giraffe: "Girafe",
  backpack: "Sac à dos",
  umbrella: "Parapluie",
  handbag: "Sac à main",
  tie: "Cravate",
  suitcase: "Valise",
  frisbee: "Frisbee",
  skis: "Skis",
  snowboard: "Snowboard",
  "sports ball": "Ballon",
  kite: "Cerf-volant",
  "baseball bat": "Bat de baseball",
  "baseball glove": "Gant de baseball",
  skateboard: "Skateboard",
  surfboard: "Planche de surf",
  "tennis racket": "Raquette de tennis",
  bottle: "Bouteille",
  "wine glass": "Verre à vin",
  cup: "Tasse",
  fork: "Fourchette",
  knife: "Couteau",
  spoon: "Cuillère",
  bowl: "Bol",
  banana: "Banane",
  apple: "Pomme",
  sandwich: "Sandwich",
  orange: "Orange",
  broccoli: "Brocoli",
  carrot: "Carotte",
  "hot dog": "Hot-dog",
  pizza: "Pizza",
  donut: "Beignet",
  cake: "Gâteau",
  chair: "Chaise",
  couch: "Canapé",
  "potted plant": "Plante en pot",
  bed: "Lit",
  "dining table": "Table",
  toilet: "Toilettes",
  tv: "Téléviseur",
  laptop: "Ordinateur portable",
  mouse: "Souris",
  remote: "Télécommande",
  keyboard: "Clavier",
  "cell phone": "Téléphone",
  microwave: "Micro-ondes",
  oven: "Four",
  toaster: "Grille-pain",
  sink: "Évier",
  refrigerator: "Réfrigérateur",
  book: "Livre",
  clock: "Horloge",
  vase: "Vase",
  scissors: "Ciseaux",
  "teddy bear": "Nounours",
  "hair drier": "Sèche-cheveux",
  toothbrush: "Brosse à dents",
};

const PALETTE: Array<[number, number, number]> = [
  [59, 130, 246],
  [34, 197, 94],
  [168, 85, 247],
  [249, 115, 22],
  [6, 182, 212],
  [236, 72, 153],
  [234, 179, 8],
  [132, 204, 22],
  [244, 63, 94],
  [20, 184, 166],
  [139, 92, 246],
  [251, 191, 36],
];

interface HaarRect {
  x: number;
  y: number;
  w: number;
  h: number;
  weight: number;
}

interface HaarWeak {
  featureIndex: number;
  threshold: number;
  leftVal: number;
  rightVal: number;
}

interface HaarStage {
  threshold: number;
  weaks: HaarWeak[];
}

class HaarCascade {
  readonly width: number;
  readonly height: number;
  readonly stages: HaarStage[];
  readonly features: HaarRect[][];

  constructor(xmlContent: string) {
    const widthMatch = xmlContent.match(/<width>(\d+)<\/width>/);
    const heightMatch = xmlContent.match(/<height>(\d+)<\/height>/);
    if (!widthMatch || !heightMatch) {
      throw new Error("Format de cascade Haar invalide (dimensions manquantes).");
    }
    this.width = Number(widthMatch[1]);
    this.height = Number(heightMatch[1]);

    const stagesSection = xmlContent.match(/<stages>([\s\S]*?)<\/stages>/)?.[1];
    const featuresSection = xmlContent.match(/<features>([\s\S]*?)<\/features>/)?.[1];
    if (!stagesSection || !featuresSection) {
      throw new Error("Format de cascade Haar invalide (stages/features manquants).");
    }

    this.stages = [];
    const stageRegex = /<stageThreshold>\s*([^\s<]+)\s*<\/stageThreshold>\s*<weakClassifiers>([\s\S]*?)<\/weakClassifiers>/g;
    let stageMatch: RegExpExecArray | null;
    while ((stageMatch = stageRegex.exec(stagesSection)) !== null) {
      const stageThreshold = Number(stageMatch[1]);
      const weakBlock = stageMatch[2];
      const weaks: HaarWeak[] = [];
      const weakRegex = /<internalNodes>\s*([^<]+)<\/internalNodes>\s*<leafValues>\s*([^<]+)<\/leafValues>/g;
      let weakMatch: RegExpExecArray | null;
      while ((weakMatch = weakRegex.exec(weakBlock)) !== null) {
        const internal = weakMatch[1].trim().split(/\s+/).map(Number);
        const leaves = weakMatch[2].trim().split(/\s+/).map(Number);
        weaks.push({
          featureIndex: internal[2],
          threshold: internal[3],
          leftVal: leaves[0],
          rightVal: leaves[1],
        });
      }
      this.stages.push({ threshold: stageThreshold, weaks });
    }

    this.features = [];
    const featureRegex = /<rects>([\s\S]*?)<\/rects>/g;
    let featureMatch: RegExpExecArray | null;
    while ((featureMatch = featureRegex.exec(featuresSection)) !== null) {
      const rectsBlock = featureMatch[1];
      const rects: HaarRect[] = [];
      const rectRegex = /<_>\s*([^<]+)<\/_>/g;
      let rectMatch: RegExpExecArray | null;
      while ((rectMatch = rectRegex.exec(rectsBlock)) !== null) {
        const parts = rectMatch[1].trim().split(/\s+/).map(Number);
        rects.push({
          x: parts[0],
          y: parts[1],
          w: parts[2],
          h: parts[3],
          weight: parts[4],
        });
      }
      this.features.push(rects);
    }
  }

  detectMultiScale(
    gray: Uint8Array,
    imgW: number,
    imgH: number,
    options: {
      scaleFactor?: number;
      minNeighbors?: number;
      minSize?: [number, number];
      maxSize?: [number, number];
    } = {}
  ): Array<[number, number, number, number]> {
    const scaleFactor = options.scaleFactor ?? 1.15;
    const minNeighbors = options.minNeighbors ?? 5;
    const [minW, minH] = options.minSize ?? [this.width, this.height];
    const [maxW, maxH] = options.maxSize ?? [imgW, imgH];

    const stride = imgW + 1;
    const sum = new Int32Array(stride * (imgH + 1));
    const sqsum = new Float64Array(stride * (imgH + 1));

    for (let y = 0; y < imgH; y++) {
      let rowSum = 0;
      let rowSqSum = 0;
      const rowOff = y * imgW;
      const outOff = (y + 1) * stride;
      const prevOff = y * stride;
      for (let x = 0; x < imgW; x++) {
        const val = gray[rowOff + x];
        rowSum += val;
        rowSqSum += val * val;
        sum[outOff + x + 1] = sum[prevOff + x + 1] + rowSum;
        sqsum[outOff + x + 1] = sqsum[prevOff + x + 1] + rowSqSum;
      }
    }

    const candidates: Array<[number, number, number, number]> = [];

    for (let scale = 1.0; ; scale *= scaleFactor) {
      const winW = Math.round(this.width * scale);
      const winH = Math.round(this.height * scale);
      if (winW > maxW || winH > maxH || winW > imgW || winH > imgH) break;
      if (winW < minW || winH < minH) continue;

      const step = Math.max(1, Math.round(scale * 2));
      const invWinArea = 1.0 / (winW * winH);

      // Pre-scale features once per scale
      const scaledFeatures = this.features.map((rects) =>
        rects.map((r) => ({
          x: Math.round(r.x * scale),
          y: Math.round(r.y * scale),
          w: Math.round(r.w * scale),
          h: Math.round(r.h * scale),
          weight: r.weight,
        }))
      );

      for (let y = 0; y <= imgH - winH; y += step) {
        for (let x = 0; x <= imgW - winW; x += step) {
          const idxTL = y * stride + x;
          const idxTR = y * stride + (x + winW);
          const idxBL = (y + winH) * stride + x;
          const idxBR = (y + winH) * stride + (x + winW);

          const winSum = sum[idxBR] - sum[idxTR] - sum[idxBL] + sum[idxTL];
          const winSqSum = sqsum[idxBR] - sqsum[idxTR] - sqsum[idxBL] + sqsum[idxTL];
          const mean = winSum * invWinArea;
          const variance = winSqSum * invWinArea - mean * mean;
          const std = variance > 1e-6 ? Math.sqrt(variance) : 1.0;

          let passed = true;
          for (let s = 0; s < this.stages.length; s++) {
            const stage = this.stages[s];
            let stageSum = 0;
            for (let w = 0; w < stage.weaks.length; w++) {
              const weak = stage.weaks[w];
              const rects = scaledFeatures[weak.featureIndex];
              let featSum = 0;
              for (let k = 0; k < rects.length; k++) {
                const r = rects[k];
                const rx1 = x + r.x;
                const ry1 = y + r.y;
                const rx2 = rx1 + r.w;
                const ry2 = ry1 + r.h;
                const rSum =
                  sum[ry2 * stride + rx2] -
                  sum[ry1 * stride + rx2] -
                  sum[ry2 * stride + rx1] +
                  sum[ry1 * stride + rx1];
                featSum += rSum * r.weight;
              }
              const normVal = (featSum * invWinArea) / std;
              stageSum += normVal < weak.threshold ? weak.leftVal : weak.rightVal;
            }
            if (stageSum < stage.threshold) {
              passed = false;
              break;
            }
          }

          if (passed) {
            candidates.push([x, y, winW, winH]);
          }
        }
      }
    }

    return groupRectangles(candidates, minNeighbors, 0.2);
  }
}

function groupRectangles(
  rects: Array<[number, number, number, number]>,
  groupThreshold: number,
  eps: number
): Array<[number, number, number, number]> {
  if (rects.length === 0) return [];
  if (groupThreshold <= 0) return rects;

  const n = rects.length;
  const labels = new Int32Array(n);
  let nextLabel = 0;

  const similar = (
    r1: [number, number, number, number],
    r2: [number, number, number, number]
  ) => {
    const delta = eps * (Math.min(r1[2], r2[2]) + Math.min(r1[3], r2[3])) * 0.5;
    return (
      Math.abs(r1[0] - r2[0]) <= delta &&
      Math.abs(r1[1] - r2[1]) <= delta &&
      Math.abs(r1[0] + r1[2] - (r2[0] + r2[2])) <= delta &&
      Math.abs(r1[1] + r1[3] - (r2[1] + r2[3])) <= delta
    );
  };

  // Disjoint-set clustering matching OpenCV partition()
  const parent = Array.from({ length: n }, (_, i) => i);
  const find = (i: number): number => {
    while (parent[i] !== i) {
      parent[i] = parent[parent[i]];
      i = parent[i];
    }
    return i;
  };
  const union = (a: number, b: number) => {
    const ra = find(a);
    const rb = find(b);
    if (ra !== rb) parent[rb] = ra;
  };

  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      if (similar(rects[i], rects[j])) {
        union(i, j);
      }
    }
  }

  const rootToLabel = new Map<number, number>();
  for (let i = 0; i < n; i++) {
    const r = find(i);
    let lbl = rootToLabel.get(r);
    if (lbl === undefined) {
      lbl = nextLabel++;
      rootToLabel.set(r, lbl);
    }
    labels[i] = lbl;
  }

  const accum = Array.from({ length: nextLabel }, () => ({
    x: 0,
    y: 0,
    w: 0,
    h: 0,
    count: 0,
  }));

  for (let i = 0; i < n; i++) {
    const g = accum[labels[i]];
    g.x += rects[i][0];
    g.y += rects[i][1];
    g.w += rects[i][2];
    g.h += rects[i][3];
    g.count += 1;
  }

  const result: Array<[number, number, number, number]> = [];
  for (const g of accum) {
    if (g.count >= groupThreshold) {
      result.push([
        Math.round(g.x / g.count),
        Math.round(g.y / g.count),
        Math.round(g.w / g.count),
        Math.round(g.h / g.count),
      ]);
    }
  }
  return result;
}

function equalizeHistogramGray(
  rgb: Uint8Array,
  width: number,
  height: number
): Uint8Array {
  const total = width * height;
  const gray = new Uint8Array(total);
  const hist = new Int32Array(256);

  for (let i = 0; i < total; i++) {
    const off = i * 3;
    const y = Math.round(0.299 * rgb[off] + 0.587 * rgb[off + 1] + 0.114 * rgb[off + 2]);
    gray[i] = y;
    hist[y] += 1;
  }

  let firstNonZero = 0;
  while (firstNonZero < 256 && hist[firstNonZero] === 0) firstNonZero++;
  if (firstNonZero === 256 || hist[firstNonZero] === total) {
    return gray;
  }

  const lut = new Uint8Array(256);
  const denom = total - hist[firstNonZero];
  let cdf = 0;
  for (let i = firstNonZero; i < 256; i++) {
    cdf += hist[i];
    lut[i] = Math.min(255, Math.max(0, Math.round(((cdf - hist[firstNonZero]) * 255) / denom)));
  }

  const out = new Uint8Array(total);
  for (let i = 0; i < total; i++) {
    out[i] = lut[gray[i]];
  }
  return out;
}

export class ObjectDetector {
  readonly modelsDir: string;
  readonly dnnScoreThreshold: number;
  faceCascade: HaarCascade | null = null;
  eyeCascade: HaarCascade | null = null;
  dnnModel: cocoSsd.ObjectDetection | null = null;
  dnnModelName: string | null = null;
  dnnError: string | null = "Chargement du modèle Deep Learning en cours...";
  lastMode: "classique" | "dnn" = "classique";
  opencvVersion = "5.0.0-wasm";

  private dnnLoadPromise: Promise<void> | null = null;
  private inferenceQueue: Promise<void> = Promise.resolve();

  constructor(modelsDir?: string, dnnScoreThreshold = 0.5) {
    this.modelsDir = modelsDir ?? path.resolve(process.cwd(), "models");
    this.dnnScoreThreshold = dnnScoreThreshold;
    this.loadHaarModels();
    void this.initOpenCvVersion();
    this.dnnLoadPromise = this.loadDnnModel();
  }

  private async initOpenCvVersion(): Promise<void> {
    try {
      const mod = cvModule as unknown as {
        ready?: Promise<unknown>;
        getBuildInformation?: () => string;
        then?: unknown;
      };
      if (mod && typeof mod.then === "function") {
        await (mod as unknown as Promise<unknown>);
      }
    } catch {
      // Keep default version label
    }
  }

  private loadHaarModels(): void {
    const facePath = path.join(this.modelsDir, "haarcascade_frontalface_default.xml");
    if (fs.existsSync(facePath)) {
      try {
        this.faceCascade = new HaarCascade(fs.readFileSync(facePath, "utf-8"));
      } catch (err) {
        console.warn("Erreur chargement Haar visage:", err);
      }
    }

    const eyePath = path.join(this.modelsDir, "haarcascade_eye.xml");
    if (fs.existsSync(eyePath)) {
      try {
        this.eyeCascade = new HaarCascade(fs.readFileSync(eyePath, "utf-8"));
      } catch (err) {
        console.warn("Erreur chargement Haar yeux:", err);
      }
    }
  }

  private async loadDnnModel(): Promise<void> {
    try {
      await tf.ready();
      this.dnnModel = await cocoSsd.load({ base: "mobilenet_v2" });
      this.dnnModelName = "ssd_mobilenet_v2_coco (tfjs)";
      this.dnnError = null;
      console.log("[RobotVisionAI] SSD MobileNet V2 (COCO) loaded via TensorFlow.js");
    } catch (err) {
      this.dnnModel = null;
      this.dnnError = `Échec du chargement du modèle DNN : ${err instanceof Error ? err.message : String(err)}`;
      console.warn("[RobotVisionAI]", this.dnnError);
    }
  }

  async ensureDnnReady(): Promise<void> {
    if (this.dnnLoadPromise) {
      await this.dnnLoadPromise;
    }
  }

  get dnnAvailable(): boolean {
    return this.dnnModel !== null;
  }

  getAvailableDetectors(): string[] {
    const available: string[] = [];
    if (this.faceCascade) available.push("Visages (Haar)");
    if (this.eyeCascade) available.push("Yeux (Haar)");
    if (this.dnnModel) available.push("80 classes COCO (SSD MobileNet V2)");
    return available;
  }

  getModelsStatus(): ModelStatusItem[] {
    return [
      {
        id: "haar_face",
        name: "Haar Cascade - visages",
        family: "OpenCV classique",
        loaded: this.faceCascade !== null,
        classes: 1,
        file: "models/haarcascade_frontalface_default.xml",
        note: "Détection frontale, sensible à l'éclairage.",
      },
      {
        id: "haar_eye",
        name: "Haar Cascade - yeux",
        family: "OpenCV classique",
        loaded: this.eyeCascade !== null,
        classes: 1,
        file: "models/haarcascade_eye.xml",
        note: "Recherche limitée aux visages détectés.",
      },
      {
        id: "ssd_mobilenet_v2",
        name: "SSD MobileNet V2 - COCO",
        family: "Deep Learning",
        loaded: this.dnnAvailable,
        classes: this.dnnAvailable ? 80 : 0,
        file: "TensorFlow.js @tensorflow-models/coco-ssd (lite_mobilenet_v2)",
        note: this.dnnError ?? "Probabilités softmax réelles, 80 classes.",
      },
      {
        id: "yolo",
        name: "YOLO (non installé)",
        family: "Deep Learning",
        loaded: false,
        classes: 0,
        file: "Aucun fichier ONNX détecté",
        note: "Non pris en charge par cette version : aucune dépendance YOLO n'est installée.",
      },
    ];
  }

  getModelInfo() {
    const estimators = this.getAvailableDetectors();
    const dnnReady = this.dnnAvailable;
    return {
      name: "RobotVision AI - Moteur de détection",
      mode: dnnReady ? "deep_learning" : "classique",
      mode_label: dnnReady
        ? "Deep Learning (SSD MobileNet V2 / COCO)"
        : "OpenCV classique (Haar Cascades)",
      architecture: dnnReady
        ? "SSD MobileNet V2 exécuté via TensorFlow.js + Haar Cascades"
        : "Haar Cascades (Adaboost Viola-Jones)",
      backend: dnnReady ? `TensorFlow.js (${tf.getBackend()}) + Node.js` : "Node.js + Sharp",
      frameworks: dnnReady
        ? ["TensorFlow.js (exécution)", "Haar Cascades (classique)"]
        : ["Haar Cascades (OpenCV XML)"],
      active_classes: estimators.length ? estimators.join(", ") : "Aucun modèle chargé",
      total_models: estimators.length,
      available_detectors: estimators,
      models: this.getModelsStatus(),
      threshold_support: {
        dnn: dnnReady,
        hog: false,
        haar: false,
        note: "Le seuil de confiance ne s'applique qu'au modèle Deep Learning.",
      },
      dnn_available: dnnReady,
      dnn_model: this.dnnModelName,
      dnn_error: this.dnnError,
      score_policy:
        "DNN : probabilité softmax réelle. Haar : aucun score calibré disponible.",
    };
  }

  static formatScore(
    score: number | null,
    scoreKind: "probability" | "svm_score" | null
  ): string {
    if (score === null || score === undefined) return "Score non disponible";
    if (scoreKind === "probability") return `${(score * 100).toFixed(1)} %`;
    if (scoreKind === "svm_score") return `Score SVM ${score >= 0 ? "+" : ""}${score.toFixed(2)}`;
    return "Score non disponible";
  }

  async detect(
    imageBuffer: Buffer,
    mode = "auto",
    scoreThreshold?: number
  ): Promise<{
    annotatedPng: Buffer;
    detections: DetectionItem[];
    elapsedMs: number;
    width: number;
    height: number;
    modeUsed: "classique" | "dnn";
  }> {
    if (scoreThreshold !== undefined) {
      if (Number.isNaN(scoreThreshold) || scoreThreshold < 0 || scoreThreshold > 1) {
        throw new Error("Le seuil de confiance doit être compris entre 0 et 1.");
      }
    }

    // Wait for initial DNN load if requesting auto or dnn
    const normalized = (mode || "auto").trim().toLowerCase();
    if (normalized !== "classique" && normalized !== "classic" && normalized !== "haar") {
      await this.ensureDnnReady();
    }

    // Serialize inference to prevent concurrent memory spikes
    let release!: () => void;
    const prev = this.inferenceQueue;
    this.inferenceQueue = new Promise<void>((res) => {
      release = res;
    });
    await prev;

    try {
      const start = performance.now();

      // Rotate according to EXIF, remove alpha to 3-channel RGB
      const rotated = sharp(imageBuffer).rotate();
      const { data, info } = await rotated
        .removeAlpha()
        .toColorspace("srgb")
        .raw()
        .toBuffer({ resolveWithObject: true });

      const width = info.width;
      const height = info.height;
      const rgb = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);

      const useDnn = this.resolveMode(normalized);
      let detections: DetectionItem[];

      if (useDnn) {
        detections = await this.detectDnn(rgb, width, height, scoreThreshold);
      } else {
        detections = this.detectClassical(rgb, width, height);
        detections = this.deduplicate(detections, 0.5);
      }

      detections.forEach((det, idx) => {
        det.id = idx + 1;
      });

      const annotatedPng = await this.drawAnnotations(
        await sharp(imageBuffer).rotate().png().toBuffer(),
        width,
        height,
        detections
      );

      this.lastMode = useDnn ? "dnn" : "classique";
      const elapsedMs = Math.round((performance.now() - start) * 10) / 10;

      return {
        annotatedPng,
        detections,
        elapsedMs,
        width,
        height,
        modeUsed: this.lastMode,
      };
    } finally {
      release();
    }
  }

  private resolveMode(normalized: string): boolean {
    if (["classique", "classic", "opencv", "haar"].includes(normalized)) {
      return false;
    }
    if (["dnn", "deep", "deep_learning", "deep-learning"].includes(normalized)) {
      if (!this.dnnAvailable) {
        throw new Error(
          this.dnnError || "Le modèle Deep Learning n'est pas chargé. Utilisez le mode classique."
        );
      }
      return true;
    }
    return this.dnnAvailable;
  }

  private async detectDnn(
    rgb: Uint8Array,
    width: number,
    height: number,
    scoreThreshold?: number
  ): Promise<DetectionItem[]> {
    if (!this.dnnModel) {
      throw new Error("Le modèle Deep Learning n'est pas chargé.");
    }
    const threshold = scoreThreshold ?? this.dnnScoreThreshold;
    const tensor = tf.tensor3d(new Int32Array(rgb), [height, width, 3], "int32");
    let predictions: cocoSsd.DetectedObject[] = [];
    try {
      predictions = await this.dnnModel.detect(tensor, 20, threshold);
    } finally {
      tensor.dispose();
    }

    const detections: DetectionItem[] = [];
    predictions.forEach((pred, idx) => {
      if (pred.score < threshold) return;
      const [bx, by, bw, bh] = pred.bbox;
      const x = Math.max(0, Math.round(bx));
      const y = Math.max(0, Math.round(by));
      const w = Math.max(1, Math.min(width - x, Math.round(bw)));
      const h = Math.max(1, Math.min(height - y, Math.round(bh)));
      const label = COCO_FR[pred.class] ?? pred.class;
      const color = PALETTE[(idx + pred.class.length) % PALETTE.length];
      detections.push({
        id: 0,
        type: label,
        score: Math.round(pred.score * 1000) / 1000,
        score_kind: "probability",
        score_text: ObjectDetector.formatScore(pred.score, "probability"),
        box: [x, y, w, h],
        color,
      });
    });

    detections.sort((a, b) => (b.score ?? 0) - (a.score ?? 0));
    return detections;
  }

  private detectClassical(
    rgb: Uint8Array,
    width: number,
    height: number
  ): DetectionItem[] {
    const detections: DetectionItem[] = [];
    const gray = equalizeHistogramGray(rgb, width, height);
    const faces: Array<[number, number, number, number]> = [];

    if (this.faceCascade) {
      const rects = this.faceCascade.detectMultiScale(gray, width, height, {
        scaleFactor: 1.15,
        minNeighbors: 5,
        minSize: [40, 40],
      });
      for (const [x, y, w, h] of rects) {
        faces.push([x, y, w, h]);
        detections.push({
          id: 0,
          type: "Visage",
          score: null,
          score_kind: null,
          score_text: ObjectDetector.formatScore(null, null),
          box: [x, y, w, h],
          color: [59, 130, 246],
        });
      }
    }

    if (this.eyeCascade && faces.length > 0) {
      for (const [fx, fy, fw, fh] of faces) {
        const roiW = fw;
        const roiH = Math.max(1, Math.floor(fh * 0.65));
        const roi = new Uint8Array(roiW * roiH);
        for (let ry = 0; ry < roiH; ry++) {
          const srcRow = (fy + ry) * width + fx;
          roi.set(gray.subarray(srcRow, srcRow + roiW), ry * roiW);
        }
        const eyes = this.eyeCascade.detectMultiScale(roi, roiW, roiH, {
          scaleFactor: 1.12,
          minNeighbors: 6,
          minSize: [15, 15],
          maxSize: [Math.max(16, Math.floor(fw * 0.4)), Math.max(16, Math.floor(fh * 0.4))],
        });
        for (const [ex, ey, ew, eh] of eyes.slice(0, 2)) {
          detections.push({
            id: 0,
            type: "Œil",
            score: null,
            score_kind: null,
            score_text: ObjectDetector.formatScore(null, null),
            box: [fx + ex, fy + ey, ew, eh],
            color: [34, 197, 94],
          });
        }
      }
    }

    return detections;
  }

  private deduplicate(
    detections: DetectionItem[],
    iouThreshold = 0.5
  ): DetectionItem[] {
    const result: DetectionItem[] = [];
    for (const det of detections) {
      let duplicate = false;
      for (const kept of result) {
        if (kept.type !== det.type) continue;
        if (iou(kept.box, det.box) >= iouThreshold) {
          duplicate = true;
          if (det.score !== null && (kept.score === null || det.score > kept.score)) {
            Object.assign(kept, det);
          }
          break;
        }
      }
      if (!duplicate) result.push(det);
    }
    return result;
  }

  private async drawAnnotations(
    pngBuffer: Buffer,
    width: number,
    height: number,
    detections: DetectionItem[]
  ): Promise<Buffer> {
    if (detections.length === 0) return pngBuffer;

    const svgParts: string[] = [];
    for (const det of detections) {
      const [x, y, w, h] = det.box;
      const [r, g, b] = det.color;
      const color = `rgb(${r},${g},${b})`;
      const badgeText =
        det.score === null
          ? `${det.type} - n/d`
          : det.score_kind === "probability"
            ? `${det.type} - ${Math.round(det.score * 100)} %`
            : `${det.type} - SVM ${det.score >= 0 ? "+" : ""}${det.score.toFixed(2)}`;

      const corner = Math.min(18, Math.max(6, Math.floor(Math.min(w, h) * 0.18)));
      const textW = Math.max(48, badgeText.length * 7.4 + 12);
      const textH = 20;
      const badgeTop =
        h < 70 || w < 90
          ? Math.min(height - textH - 2, y + 2)
          : Math.max(0, y - textH - 2);
      const badgeX = Math.min(Math.max(0, x), Math.max(0, width - textW));

      svgParts.push(
        `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="none" stroke="${color}" stroke-width="2" />`,
        `<path d="M ${x} ${y + corner} L ${x} ${y} L ${x + corner} ${y} ` +
          `M ${x + w - corner} ${y} L ${x + w} ${y} L ${x + w} ${y + corner} ` +
          `M ${x} ${y + h - corner} L ${x} ${y + h} L ${x + corner} ${y + h} ` +
          `M ${x + w - corner} ${y + h} L ${x + w} ${y + h} L ${x + w} ${y + h - corner}" ` +
          `fill="none" stroke="${color}" stroke-width="3" stroke-linecap="round" />`,
        `<rect x="${badgeX}" y="${badgeTop}" width="${textW}" height="${textH}" rx="3" fill="${color}" />`,
        `<text x="${badgeX + 6}" y="${badgeTop + 14}" font-family="Inter, Arial, sans-serif" font-size="12" font-weight="600" fill="#ffffff">${escapeXml(badgeText)}</text>`
      );
    }

    const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">${svgParts.join("")}</svg>`;
    return sharp(pngBuffer)
      .composite([{ input: Buffer.from(svg), top: 0, left: 0 }])
      .png()
      .toBuffer();
  }
}

function iou(
  boxA: [number, number, number, number],
  boxB: [number, number, number, number]
): number {
  const [ax, ay, aw, ah] = boxA;
  const [bx, by, bw, bh] = boxB;
  const x1 = Math.max(ax, bx);
  const y1 = Math.max(ay, by);
  const x2 = Math.min(ax + aw, bx + bw);
  const y2 = Math.min(ay + ah, by + bh);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  if (inter === 0) return 0;
  const union = aw * ah + bw * bh - inter;
  return union ? inter / union : 0;
}

function escapeXml(value: string): string {
  return value
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;");
}
