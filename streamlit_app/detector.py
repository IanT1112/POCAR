"""Inferencia de POCAR con ONNX Runtime (sin PyTorch ni Ultralytics)."""
import cv2
import numpy as np
import onnxruntime as ort

TAM = 640


class Detector:
    def __init__(self, ruta):
        op = ort.SessionOptions()
        op.intra_op_num_threads = 2
        self.sesion = ort.InferenceSession(str(ruta), op, providers=["CPUExecutionProvider"])
        self.entrada = self.sesion.get_inputs()[0].name

    def predecir(self, rgb, conf=0.324, iou=0.7):
        """Recibe una imagen RGB (H, W, 3) y devuelve [(confianza, [x1, y1, x2, y2])]."""
        alto, ancho = rgb.shape[:2]
        r = min(TAM / alto, TAM / ancho)
        an, al = max(1, round(ancho * r)), max(1, round(alto * r))
        im = rgb if (an, al) == (ancho, alto) else cv2.resize(rgb, (an, al), interpolation=cv2.INTER_LINEAR)
        # Relleno minimo hasta multiplo de 32, igual que Ultralytics
        dx, dy = ((TAM - an) % 32) / 2, ((TAM - al) % 32) / 2
        izq, sup = round(dx - 0.1), round(dy - 0.1)
        im = cv2.copyMakeBorder(im, sup, round(dy + 0.1), izq, round(dx + 0.1),
                                cv2.BORDER_CONSTANT, value=(114, 114, 114))
        x = np.ascontiguousarray(im.transpose(2, 0, 1)[None], dtype=np.float32) / 255
        s = self.sesion.run(None, {self.entrada: x})[0][0]  # (5, N): cx, cy, w, h, conf
        s = s[:, s[4] > conf]
        cx, cy, w, h, c = s
        cajas = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
        orden = list(np.argsort(-c))
        res = []
        while orden and len(res) < 300:
            i, *orden = orden
            b = cajas[i]
            xy = (b - [izq, sup, izq, sup]) / r
            xy = np.clip(xy, 0, [ancho, alto, ancho, alto])
            res.append((float(c[i]), [float(v) for v in xy]))
            if orden:
                o = cajas[orden]
                inter = (np.clip(np.minimum(b[2], o[:, 2]) - np.maximum(b[0], o[:, 0]), 0, None)
                         * np.clip(np.minimum(b[3], o[:, 3]) - np.maximum(b[1], o[:, 1]), 0, None))
                union = ((b[2] - b[0]) * (b[3] - b[1])
                         + (o[:, 2] - o[:, 0]) * (o[:, 3] - o[:, 1]) - inter)
                orden = [k for k, v in zip(orden, inter / union) if v <= iou]
        return res
