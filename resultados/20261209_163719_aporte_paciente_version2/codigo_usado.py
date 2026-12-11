# ======================================================================
# experimento_aporte_resnet18_mobilenetv4.py
# Aporte sobre el articulo semilla (Deepak y Ameer, 2020):
#   mismo metodo (transfer learning + red siamesa contrastiva + recuperacion
#   por distancia euclidiana en 2-D, K = 5), cambiando la red base por
#   ResNet18 y MobileNetV4, con fine-tuning parcial (ultimos bloques).
#   Dos protocolos de pliegues (interruptor PROTOCOLO en la Celda 1):
#     "paciente"  los 5 pliegues de cvind.mat, sin pacientes repetidos entre pliegues (evita fuga)
#     "imagen"    los mismos 5 pliegues por imagen de la reproduccion en MATLAB (V2)
#
# Orden del experimento (una celda por paso):
#   Celda 1  Configuracion, rutas y registro
#   Celda 2  Datos (las mismas imagenes de MATLAB), 5 pliegues y verificacion de fuga por paciente
#   Celda 3  Transfer learning con fine-tuning parcial, un modelo por pliegue
#   Celda 4  Evaluacion como clasificador: matriz de confusion y tabla por pliegue
#   Celda 5  Red siamesa y recuperacion (mAP y Precision@10), como el articulo
#   Celda 6  Comparacion final (incluye GoogLeNet de la reproduccion en MATLAB)
#   Celda 7  Registro de la ejecucion (config.json, bitacora, copia del codigo)
#   Celda 8  Demostracion opcional: elegir una imagen, clasificarla y recuperar
#
# Todo queda guardado en resultados_python/AAAAMMDD_HHMMSS_aporte/ (una carpeta
# nueva por ejecucion, nunca se sobrescribe):
#   registro.txt                         todo lo que se imprime, con la hora
#   config.json                          configuracion, protocolo, fuga por paciente, versiones y resumen
#   codigo_usado.py                      copia exacta de este archivo
#   historial_entrenamiento_<modelo>.csv perdida y exactitud por pliegue y epoca
#   tabla_clasificacion_<modelo>.csv     la tabla del Dr. (K=1..5, media, desv.)
#   matrices_confusion_<modelo>.csv      matriz de cada pliegue y la suma
#   predicciones_<modelo>.csv            prediccion y probabilidades de cada imagen
#   tabla_recuperacion_<modelo>.csv      mAP y Prec@10 por pliegue y por clase
#   recuperacion_por_consulta_<modelo>.csv  AP, Prec@10 y 10 vecinos de cada consulta
#   siamesas_<modelo>.pt, espacio2d_<modelo>.npz  redes siamesas y vectores 2-D
#   grafico_*.png                        todos los graficos
# Ademas: pacientes_pid.csv (paciente de cada imagen), resultados_python/bitacora_python.csv (una fila por modelo y ejecucion)
# y cache_python/ (modelos entrenados por pliegue, para no repetir horas).
# ======================================================================

# %% Celda 1, configuracion, rutas y registro
import os, glob, json, csv, time, platform, shutil
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt

# --- Rutas ---
# PROYECTO = carpeta de la reproduccion en MATLAB. Solo se LEE de ahi (imagenes, etiquetas, pliegues). No se escribe nada.
PROYECTO = "D:/CURSOS UNIVERSIDAD/CURSOS 2026 II/Metodologia de la Investigacion Cientifica/EXPERIMENTO 2/reproduccion_deepak2020/reproduccion_deepak2020"
# SALIDA = carpeta del experimento propio. Aqui van este script, los resultados, la cache y la bitacora.
SALIDA = "D:/CURSOS UNIVERSIDAD/CURSOS 2026 II/Metodologia de la Investigacion Cientifica/EXPERIMENTO 2/experimento_propio"
NOMBRE_SCRIPT = "experimento_aporte_resnet18_mobilenetv4_Version3.py"     # este archivo, guardado en SALIDA

# --- Interruptores ---
MODO_PRUEBA = False       # True = prueba rapida (1 pliegue, 1 epoca, pocas imagenes). False = experimento completo
ETIQUETA = "version2"     # nombre que se agrega a la carpeta de resultados y a la cache (usa "" para no agregar nada)
NUM_HILOS = None          # None = todos los nucleos. Pon 2 solo si MATLAB esta corriendo al mismo tiempo
PROTOCOLO = "paciente"      # "paciente" = pliegues de cvind.mat, ningun paciente en dos pliegues (recomendado, evita fuga)
                          # "imagen"   = los mismos pliegues por imagen de la reproduccion en MATLAB (V2)
                          # Corre uno y luego el otro: cada protocolo guarda sus resultados y su cache por separado.

# --- Modelos del aporte (pesos de ImageNet, libreria timm) ---
MODELOS = {
    "ResNet18":    "resnet18.tv_in1k",
    "MobileNetV4": "mobilenetv4_conv_small.e2400_r224_in1k",
}
BLOQUES_ENTRENABLES = 2   # fine-tuning parcial: se reentrenan los ultimos 1 o 2 bloques; el resto queda fijo

# --- Hiperparametros del articulo semilla (Tabla 5) ---
SEMILLA = 1               # la misma semilla de los pliegues de MATLAB
EPOCAS = 15
LOTE = 20
TASA = 3e-4               # tasa de aprendizaje de los bloques reentrenados
FACTOR_CAPA_NUEVA = 10    # la capa de salida nueva aprende 10 veces mas rapido (learning factor 10)
SNN_CAPAS = (400, 200)
SNN_ITER = 600
SNN_LOTE = 15
SNN_TASA = 1e-4
SNN_MARGEN = 0.2
NORMALIZAR_L2 = False      # cada vector de caracteristicas se divide por su norma antes de la red siamesa (False = igual que el articulo)

CLASES = ["Meningioma", "Glioma", "Pituitario"]
COLORES = {"ResNet18": "tab:blue", "MobileNetV4": "tab:orange", "GoogLeNet (MATLAB)": "tab:gray"}

if MODO_PRUEBA:
    EPOCAS, SNN_ITER = 1, 100
    PLIEGUES = [0]                 # solo K = 1
    MAX_ENTRENAMIENTO = 200        # imagenes de entrenamiento por pliegue
else:
    PLIEGUES = [0, 1, 2, 3, 4]     # K = 1 ... 5
    MAX_ENTRENAMIENTO = None

sufijo = ("_" + ETIQUETA if ETIQUETA else "") + ("_PRUEBA" if MODO_PRUEBA else "")
BASE_RES = f"{SALIDA}/resultados_python"
assert PROTOCOLO in ("paciente", "imagen"), 'PROTOCOLO debe ser "paciente" o "imagen"'
RESULTADOS = f"{BASE_RES}/{datetime.now():%Y%m%d_%H%M%S}_aporte_{PROTOCOLO}{sufijo}{'_L2' if NORMALIZAR_L2 else ''}"   # una carpeta por ejecucion
CACHE = f"{SALIDA}/cache_python{sufijo}"                                 # modelos ya entrenados
os.makedirs(RESULTADOS, exist_ok=True)
os.makedirs(CACHE, exist_ok=True)

ARCHIVO_LOG = f"{RESULTADOS}/registro.txt"
def decir(texto):                          # imprime y guarda cada linea en registro.txt
    print(texto)
    with open(ARCHIVO_LOG, "a", encoding="utf-8") as f:
        f.write(f"[{datetime.now():%H:%M:%S}] {texto}\n")

def guardar_fig(archivo):                  # guarda el grafico en la carpeta de esta ejecucion y lo muestra
    plt.tight_layout()
    plt.savefig(f"{RESULTADOS}/{archivo}", dpi=150, bbox_inches="tight")
    plt.show()

decir(f"Inicio: {datetime.now():%d/%m/%Y %H:%M:%S}")
decir(f"Modo prueba: {MODO_PRUEBA} | Protocolo de pliegues: {PROTOCOLO} | Normalizacion L2 antes de la siamesa: {NORMALIZAR_L2} | Resultados en: {RESULTADOS}")
T_INICIO = time.time()


# %% Celda 2, datos y los mismos 5 pliegues de MATLAB
import scipy.io as sio
from PIL import Image

# Etiquetas (1 = meningioma, 2 = glioma, 3 = pituitario), las mismas de MATLAB
label = sio.loadmat(f"{PROYECTO}/label.mat")["label"].ravel().astype(int)
y = label - 1                                  # 0, 1, 2
N = len(y)

# Los 5 pliegues segun el protocolo elegido
if PROTOCOLO == "imagen":
    # Los pliegues por imagen de la reproduccion (V1 y V2 usan la misma particion con semilla 1)
    candidatos = sorted(glob.glob(f"{PROYECTO}/resultados/v*_imagen_semilla{SEMILLA}_*/resultados.mat"))
    candidatos += glob.glob(f"{PROYECTO}/resultados/corrida_inicial_v1/resultados_v1_semilla{SEMILLA}.mat")
    assert candidatos, "No encuentro los resultados de MATLAB con los pliegues (resultados.mat)."
    def leer_idx(ruta):                       # vector idx (pliegue de cada imagen) de un resultados.mat de MATLAB
        try:
            try:
                v = sio.loadmat(ruta)["idx"]
            except (NotImplementedError, ValueError):                    # formato v7.3 (HDF5)
                import h5py
                with h5py.File(ruta, "r") as f:
                    v = np.array(f["idx"])
            v = np.asarray(v).ravel().astype(int) - 1                    # 0..4
            return v if len(v) == N and sorted(set(v.tolist())) == [0, 1, 2, 3, 4] else None
        except Exception:
            return None
    leidos = [(c, leer_idx(c)) for c in candidatos]
    validos = [(c, v) for c, v in leidos if v is not None]
    assert validos, "Ningun resultados.mat de MATLAB trae un idx valido de 5 pliegues: " + ", ".join(os.path.relpath(c, PROYECTO) for c in candidatos)
    origen, idx = validos[0]
    for c, v in validos[1:]:
        if not np.array_equal(v, idx):
            decir(f"AVISO: los pliegues de {os.path.relpath(c, PROYECTO)} no coinciden con los de {os.path.relpath(origen, PROYECTO)}; se usan los de este ultimo.")
    ORIGEN_PLIEGUES = os.path.relpath(origen, PROYECTO)
else:
    # Los pliegues por paciente del dataset (cvind.mat): todos los cortes de un paciente caen en el mismo pliegue
    ruta_cv = f"{PROYECTO}/cvind.mat"
    assert os.path.exists(ruta_cv), f"No encuentro {ruta_cv}"
    arr = None
    try:
        variables = {k: v for k, v in sio.loadmat(ruta_cv).items() if not k.startswith("__")}
    except (NotImplementedError, ValueError):         # cvind.mat esta en formato v7.3 (HDF5)
        import h5py
        variables = {}
        with h5py.File(ruta_cv, "r") as f:
            for k in f.keys():
                if isinstance(f[k], h5py.Dataset):
                    variables[k] = np.array(f[k])
    for nombre_var, valor in variables.items():
        a = np.asarray(valor).ravel()
        if a.size == N and np.issubdtype(a.dtype, np.number):
            arr = a.astype(int); break
    assert arr is not None, "cvind.mat no trae un vector con un valor por imagen"
    idx = arr - arr.min()                                              # 0..4
    assert sorted(set(idx.tolist())) == [0, 1, 2, 3, 4], "cvind.mat no tiene 5 pliegues"
    ORIGEN_PLIEGUES = "cvind.mat"
decir(f"Protocolo: {PROTOCOLO} | Pliegues tomados de: {ORIGEN_PLIEGUES}")
for k in range(5):
    m = idx == k
    decir(f"Pliegue K={k+1}: {int(m.sum())} imagenes de prueba "
          f"(M={int((y[m]==0).sum())}, G={int((y[m]==1).sum())}, P={int((y[m]==2).sum())})")

# Verificacion de fuga por paciente: cada archivo datos_mat/N.mat trae el identificador del paciente (cjdata.PID).
# Se lee una sola vez y se guarda en pacientes_pid.csv; asi se puede medir cuantos pacientes quedan en mas de un pliegue.
def leer_pid(i):
    ruta = f"{PROYECTO}/datos_mat/{i+1}.mat"
    try:
        import h5py                                  # los .mat de Figshare son formato v7.3 (HDF5)
        with h5py.File(ruta, "r") as f:
            return "".join(chr(int(c)) for c in np.array(f["cjdata"]["PID"]).ravel())
    except Exception:
        try:
            return str(sio.loadmat(ruta, squeeze_me=True, struct_as_record=False)["cjdata"].PID)
        except Exception:
            return None

ruta_pid = f"{SALIDA}/pacientes_pid.csv"
PID = None
if os.path.exists(ruta_pid):
    with open(ruta_pid, encoding="utf-8") as f:
        filas_pid = list(csv.reader(f))[1:]
    if len(filas_pid) == N:
        PID = np.array([r[1] for r in filas_pid])
if PID is None:
    inicio = time.time()
    lista = [leer_pid(i) for i in range(N)]
    if all(v is not None for v in lista):
        PID = np.array(lista)
        with open(ruta_pid, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["imagen", "PID"])
            w.writerows([[f"{i+1}.jpg", PID[i]] for i in range(N)])
        decir(f"Identificadores de paciente leidos de datos_mat en {time.time()-inicio:.0f} s y guardados en pacientes_pid.csv")
FUGA = None
if PID is not None:
    pacientes = sorted(set(PID.tolist()))
    en_varios = [p for p in pacientes if len(set(idx[PID == p].tolist())) > 1]
    en_prueba_y_entren = 0                       # imagenes de prueba cuyo paciente tambien tiene cortes en entrenamiento
    for k in range(5):
        pac_entren = set(PID[idx != k].tolist())
        en_prueba_y_entren += int(sum(p in pac_entren for p in PID[idx == k]))
    FUGA = {"pacientes": len(pacientes), "pacientes_en_mas_de_un_pliegue": len(en_varios),
            "imagenes_de_prueba_con_su_paciente_en_entrenamiento": en_prueba_y_entren,
            "porcentaje_imagenes": round(100 * en_prueba_y_entren / N, 2)}
    decir(f"Fuga por paciente con el protocolo '{PROTOCOLO}': {len(en_varios)} de {len(pacientes)} pacientes aparecen en mas de un pliegue; "
          f"{en_prueba_y_entren} de {N} imagenes de prueba ({FUGA['porcentaje_imagenes']} %) tienen otro corte de su paciente en el entrenamiento")
    if PROTOCOLO == "paciente" and en_varios:
        decir("AVISO: con el protocolo por paciente no deberia haber pacientes repetidos entre pliegues; revisa cvind.mat.")
else:
    decir("AVISO: no pude leer los identificadores de paciente de datos_mat (prueba: pip install h5py); sigo sin la verificacion de fuga.")

# Las mismas imagenes que uso MATLAB (DATASET/1.jpg ... 3064.jpg, 224x224x3, normalizadas a [0,1])
inicio = time.time()
IMAGENES = np.stack([np.asarray(Image.open(f"{PROYECTO}/DATASET/{i+1}.jpg").convert("RGB"))
                     for i in range(N)])        # N x 224 x 224 x 3, en memoria
decir(f"Imagenes cargadas: {IMAGENES.shape} en {time.time()-inicio:.0f} s")

# Grafico 1: imagenes por clase
plt.figure(figsize=(5.5, 4))
cuentas = [int((y == c).sum()) for c in range(3)]
plt.bar(CLASES, cuentas, color=["tab:purple", "tab:red", "tab:green"])
for i, v in enumerate(cuentas):
    plt.text(i, v, str(v), ha="center", va="bottom")
plt.ylabel("Cantidad de imagenes"); plt.title(f"Dataset Figshare, {N} imagenes")
guardar_fig("grafico_1_imagenes_por_clase.png")

# Grafico 2: los 5 pliegues con su balance de clases
plt.figure(figsize=(6, 4))
abajo = np.zeros(5)
for c, color in zip(range(3), ["tab:purple", "tab:red", "tab:green"]):
    v = np.array([int(((idx == k) & (y == c)).sum()) for k in range(5)])
    plt.bar([f"K={k+1}" for k in range(5)], v, bottom=abajo, color=color, label=CLASES[c]); abajo += v
plt.ylabel("Imagenes de prueba")
plt.title(f"Los 5 pliegues, protocolo por {PROTOCOLO}", fontsize=10, pad=28)
plt.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8, frameon=False)
guardar_fig("grafico_2_pliegues.png")


# %% Celda 3, transfer learning con fine-tuning parcial (un modelo por pliegue)
import torch, torch.nn as nn, timm

if NUM_HILOS:
    torch.set_num_threads(NUM_HILOS)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
decir(f"Dispositivo: {device} | hilos: {torch.get_num_threads()}")
MEDIA = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
DESV = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

def a_tensor(indices):                        # imagenes (uint8) a tensor normalizado como ImageNet
    x = torch.from_numpy(IMAGENES[indices]).permute(0, 3, 1, 2).float() / 255.0
    return ((x - MEDIA) / DESV).to(device)

def lista_bloques(modelo):                    # bloques en orden, del primero al ultimo
    if hasattr(modelo, "layer4"):             # ResNet18: 8 bloques residuales
        return [b for capa in (modelo.layer1, modelo.layer2, modelo.layer3, modelo.layer4) for b in capa]
    return [b for etapa in modelo.blocks for b in etapa]   # MobileNetV4: 17 bloques

def crear_modelo(nombre_timm, n_bloques):
    modelo = timm.create_model(nombre_timm, pretrained=True, num_classes=3)
    for p in modelo.parameters():             # todo queda fijo...
        p.requires_grad = False
    bloques = lista_bloques(modelo)
    for b in bloques[-n_bloques:]:            # ...menos los ultimos bloques
        for p in b.parameters():
            p.requires_grad = True
    cabeza = [modelo.get_classifier()]        # capa de salida nueva (3 clases)
    for nombre in ("conv_head", "norm_head"):  # en MobileNetV4, la capa entre los bloques y la salida
        if getattr(modelo, nombre, None) is not None:
            cabeza.append(getattr(modelo, nombre))
    for c in cabeza:
        for p in c.parameters():
            p.requires_grad = True
    total = sum(p.numel() for p in modelo.parameters())
    entrenables = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    info = {"bloques_totales": len(bloques), "bloques_entrenados": n_bloques,
            "porcentaje_bloques": round(100 * n_bloques / len(bloques), 1),
            "parametros_totales": total, "parametros_entrenables": entrenables,
            "porcentaje_entrenable": round(100 * entrenables / total, 1)}
    return modelo.to(device), info

def modo_entrenamiento(modelo):               # las capas fijas siguen en modo evaluacion (BatchNorm no cambia)
    modelo.train()
    for mod in modelo.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            if not any(p.requires_grad for p in mod.parameters()):
                mod.eval()

@torch.no_grad()
def predecir(modelo, indices, lote=64):      # probabilidades (softmax) y caracteristicas de la penultima capa
    modelo.eval()
    probs, feats, ms = [], [], []
    for b, a in enumerate(range(0, len(indices), lote)):
        x = a_tensor(indices[a:a+lote])
        t0 = time.perf_counter()
        f = modelo.forward_head(modelo.forward_features(x), pre_logits=True)
        s = modelo.get_classifier()(f)
        if b > 0: ms.append(1000 * (time.perf_counter() - t0) / len(x))   # el primer lote es calentamiento
        feats.append(f.cpu().numpy()); probs.append(torch.softmax(s, 1).cpu().numpy())
    return np.concatenate(probs), np.concatenate(feats).astype(np.float32), (float(np.median(ms)) if ms else float("nan"))

RES = {nombre: {} for nombre in MODELOS}      # aqui se guarda todo, por modelo y pliegue
for nombre, nombre_timm in MODELOS.items():
    for k in PLIEGUES:
        archivo = f"{CACHE}/{nombre}_{PROTOCOLO}_bloques{BLOQUES_ENTRENABLES}_ep{EPOCAS}_K{k+1}.pt"
        prueba = np.where(idx == k)[0]
        entren = np.where(idx != k)[0]
        if MAX_ENTRENAMIENTO:
            entren = np.random.default_rng(SEMILLA).permutation(entren)[:MAX_ENTRENAMIENTO]
        if os.path.exists(archivo):           # este pliegue ya se entreno antes
            r = torch.load(archivo, weights_only=False)
            decir(f"{nombre} K={k+1}: REUTILIZADO de {os.path.basename(archivo)} "
                  f"(entrenado el {datetime.fromtimestamp(os.path.getmtime(archivo)):%d/%m/%Y %H:%M})")
            RES[nombre][k] = r
            continue

        torch.manual_seed(SEMILLA * 10 + k); rng = np.random.default_rng(SEMILLA * 10 + k)
        modelo, info = crear_modelo(nombre_timm, BLOQUES_ENTRENABLES)
        if k == PLIEGUES[0]:
            decir(f"{nombre}: se reentrenan {info['bloques_entrenados']} de {info['bloques_totales']} bloques "
                  f"({info['porcentaje_bloques']} % de la profundidad) + salida; "
                  f"{info['parametros_entrenables']:,} de {info['parametros_totales']:,} parametros ({info['porcentaje_entrenable']} %)")
        cabeza = list(modelo.get_classifier().parameters())
        ids_cabeza = {id(p) for p in cabeza}
        resto = [p for p in modelo.parameters() if p.requires_grad and id(p) not in ids_cabeza]
        opt = torch.optim.Adam([{"params": resto, "lr": TASA},
                                {"params": cabeza, "lr": TASA * FACTOR_CAPA_NUEVA}])
        criterio = nn.CrossEntropyLoss()
        y_t = torch.from_numpy(y).long().to(device)
        hist = {"perdida": [], "exactitud": [], "exactitud_prueba": []}
        inicio = time.time()
        for ep in range(EPOCAS):
            modo_entrenamiento(modelo)
            orden = rng.permutation(entren)   # se mezclan las imagenes en cada epoca
            perdida_total, correctos = 0.0, 0
            cortes = list(range(0, len(orden), LOTE))
            if len(cortes) > 1 and len(orden) - cortes[-1] == 1:
                cortes.pop()   # un lote de 1 imagen rompe la BatchNorm de la cabeza de MobileNetV4; se une al lote anterior
            for i_c, a in enumerate(cortes):
                lote = orden[a:(cortes[i_c + 1] if i_c + 1 < len(cortes) else len(orden))]
                salida = modelo(a_tensor(lote))
                perdida = criterio(salida, y_t[lote])
                opt.zero_grad(); perdida.backward(); opt.step()
                perdida_total += perdida.item() * len(lote)
                correctos += (salida.argmax(1) == y_t[lote]).sum().item()
            p_prueba, _, _ = predecir(modelo, prueba)   # solo para la curva; no se usa para decidir nada
            hist["perdida"].append(perdida_total / len(orden))
            hist["exactitud"].append(100 * correctos / len(orden))
            hist["exactitud_prueba"].append(100 * float((p_prueba.argmax(1) == y[prueba]).mean()))
            decir(f"{nombre} K={k+1} epoca {ep+1}/{EPOCAS}: perdida {hist['perdida'][-1]:.4f}, "
                  f"exactitud entrenamiento {hist['exactitud'][-1]:.2f} %, prueba {hist['exactitud_prueba'][-1]:.2f} % "
                  f"({(time.time()-inicio)/60:.1f} min)")
        minutos = (time.time() - inicio) / 60

        todos = np.arange(N)
        probs_todas, feats_todas, ms_img = predecir(modelo, todos)   # caracteristicas de las 3064 imagenes
        r = {"probs_prueba": probs_todas[prueba], "feats": feats_todas, "hist": hist, "info": info,
             "minutos": minutos, "ms_por_imagen": ms_img, "estado": modelo.state_dict(),
             "n_entrenamiento": len(entren)}
        torch.save(r, archivo)
        RES[nombre][k] = r
        decir(f"{nombre} K={k+1}: entrenado en {minutos:.1f} min, {ms_img:.2f} ms por imagen")

# Grafico 3: curvas de entrenamiento por modelo (una linea por pliegue)
fig, ejes = plt.subplots(len(MODELOS), 2, figsize=(11, 4.6 * len(MODELOS)), squeeze=False)
for fila, nombre in enumerate(MODELOS):
    for k in PLIEGUES:
        h = RES[nombre][k]["hist"]; ep = range(1, len(h["perdida"]) + 1)
        ejes[fila, 0].plot(ep, h["perdida"], marker="o", ms=3, label=f"K={k+1}")
        ejes[fila, 1].plot(ep, h["exactitud"], marker="o", ms=3, label=f"K={k+1} entrenamiento")
        ejes[fila, 1].plot(ep, h["exactitud_prueba"], ls="--", label=f"K={k+1} prueba")
    ejes[fila, 0].set_title(f"{nombre}, perdida por epoca"); ejes[fila, 0].set_xlabel("Epoca"); ejes[fila, 0].set_ylabel("Perdida")
    ejes[fila, 1].set_title(f"{nombre}, exactitud por epoca"); ejes[fila, 1].set_xlabel("Epoca"); ejes[fila, 1].set_ylabel("Exactitud (%)")
    ejes[fila, 0].legend(fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)   # leyenda debajo, no tapa las curvas
    ejes[fila, 1].legend(fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)
guardar_fig("grafico_3_curvas_entrenamiento.png")

# Historial completo de entrenamiento (una fila por modelo, pliegue y epoca)
for nombre in MODELOS:
    with open(f"{RESULTADOS}/historial_entrenamiento_{nombre}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["pliegue", "epoca", "perdida", "exactitud_entrenamiento", "exactitud_prueba"])
        for k in PLIEGUES:
            h = RES[nombre][k]["hist"]
            for e in range(len(h["perdida"])):
                w.writerow([f"K={k+1}", e + 1, round(h["perdida"][e], 6), round(h["exactitud"][e], 4), round(h["exactitud_prueba"][e], 4)])
    decir(f"Guardado historial_entrenamiento_{nombre}.csv")


# %% Celda 4, evaluacion como clasificador: matriz de confusion y tabla por pliegue
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, accuracy_score, roc_auc_score, roc_curve

def metricas_clasificacion(y_real, probs):
    y_pred = probs.argmax(1)
    cm = confusion_matrix(y_real, y_pred, labels=[0, 1, 2])
    recall = cm.diagonal() / np.maximum(cm.sum(1), 1)                 # recall de cada clase, desde la matriz
    prec, _, f1, _ = precision_recall_fscore_support(y_real, y_pred, labels=[0, 1, 2], average="macro", zero_division=0)
    try:
        auc = roc_auc_score(y_real, probs, multi_class="ovr", average="macro", labels=[0, 1, 2])
    except ValueError:                                                # si falta alguna clase (solo en modo prueba)
        auc = float("nan")
    return cm, {"recall_meningioma": 100 * recall[0], "recall_glioma": 100 * recall[1], "recall_pituitario": 100 * recall[2],
                "precision": 100 * prec, "f1": 100 * f1, "exactitud": 100 * accuracy_score(y_real, y_pred), "auc": 100 * auc}

COLUMNAS = ["recall_meningioma", "recall_glioma", "recall_pituitario", "precision", "f1", "exactitud", "auc"]
TABLAS, MATRICES = {}, {}
for nombre in MODELOS:
    filas, cm_total, cm_pliegues = [], np.zeros((3, 3), dtype=int), {}
    for k in PLIEGUES:
        prueba = np.where(idx == k)[0]
        cm, met = metricas_clasificacion(y[prueba], RES[nombre][k]["probs_prueba"])
        cm_total += cm; cm_pliegues[k] = cm
        filas.append([f"K={k+1}"] + [met[c] for c in COLUMNAS])
    MATRICES_PLIEGUE = globals().setdefault("MATRICES_PLIEGUE", {}); MATRICES_PLIEGUE[nombre] = cm_pliegues

    # Matriz de confusion de cada pliegue y la suma (conteos)
    with open(f"{RESULTADOS}/matrices_confusion_{nombre}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["pliegue", "clase_real"] + [f"predicha_{c}" for c in CLASES])
        for k in PLIEGUES:
            for i in range(3):
                w.writerow([f"K={k+1}", CLASES[i]] + cm_pliegues[k][i].tolist())
        for i in range(3):
            w.writerow(["Suma", CLASES[i]] + cm_total[i].tolist())

    # Prediccion de cada imagen de prueba (para revisar cualquier caso)
    with open(f"{RESULTADOS}/predicciones_{nombre}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["imagen", "pliegue", "clase_real", "clase_predicha", "acierto"] + [f"prob_{c}" for c in CLASES])
        for k in PLIEGUES:
            prueba = np.where(idx == k)[0]; pr = RES[nombre][k]["probs_prueba"]
            for j, im in enumerate(prueba):
                c = int(pr[j].argmax())
                w.writerow([f"{im+1}.jpg", f"K={k+1}", CLASES[y[im]], CLASES[c], int(c == y[im])] + [round(float(v), 6) for v in pr[j]])
    valores = np.array([f[1:] for f in filas], dtype=float)
    filas.append(["Media"] + list(np.nanmean(valores, 0)))
    filas.append(["Desv. est."] + (list(np.nanstd(valores, 0, ddof=1)) if len(PLIEGUES) > 1 else [0.0] * len(COLUMNAS)))
    TABLAS[nombre], MATRICES[nombre] = filas, cm_total

    with open(f"{RESULTADOS}/tabla_clasificacion_{nombre}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["pliegue"] + COLUMNAS)
        w.writerows([[fi[0]] + [round(v, 2) for v in fi[1:]] for fi in filas])
    decir(f"\nTABLA DE CLASIFICACION, {nombre} (%)")
    decir("Pliegue     Rec.Men  Rec.Gli  Rec.Pit  Precis.  F1       Exact.   AUC")
    for fi in filas:
        decir(f"{fi[0]:<11} " + "  ".join(f"{v:6.2f} " for v in fi[1:]))

# Grafico 4: matriz de confusion (suma de los pliegues), conteos y normalizada con "x de y"
fig, ejes = plt.subplots(len(MODELOS), 2, figsize=(11, 4.6 * len(MODELOS)), squeeze=False)
for fila, nombre in enumerate(MODELOS):
    cm = MATRICES[nombre]; cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    for col, (mat, titulo) in enumerate([(cm, "conteos"), (cmn, "normalizada por fila")]):
        ax = ejes[fila, col]
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                txt = f"{cm[i, j]}" if col == 0 else f"{100*cmn[i, j]:.1f} %\n({cm[i, j]} de {cm[i].sum()})"
                ax.text(j, i, txt, ha="center", va="center", color="white" if cmn[i, j] > 0.5 else "black", fontsize=9)
        ax.set_xticks(range(3)); ax.set_xticklabels(CLASES); ax.set_yticks(range(3)); ax.set_yticklabels(CLASES)
        ax.set_xlabel("Clase predicha"); ax.set_ylabel("Clase real")
        ax.set_title(f"{nombre}, matriz de confusion ({titulo})")
guardar_fig("grafico_4_matrices_confusion.png")

# Grafico 4b: matriz de confusion de cada pliegue (conteos)
fig, ejes = plt.subplots(len(MODELOS), len(PLIEGUES), figsize=(3.6 * len(PLIEGUES), 3.6 * len(MODELOS)), squeeze=False)
for fila, nombre in enumerate(MODELOS):
    for col, k in enumerate(PLIEGUES):
        cm = MATRICES_PLIEGUE[nombre][k]; cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1); ax = ejes[fila, col]
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cmn[i, j] > 0.5 else "black", fontsize=9)
        ax.set_xticks(range(3)); ax.set_xticklabels(["Men", "Gli", "Pit"]); ax.set_yticks(range(3)); ax.set_yticklabels(["Men", "Gli", "Pit"])
        ax.set_title(f"{nombre}, K={k+1}", fontsize=9)
        if col == 0: ax.set_ylabel("Clase real")
        if fila == len(MODELOS) - 1: ax.set_xlabel("Clase predicha")
guardar_fig("grafico_4b_matrices_por_pliegue.png")

# Grafico 5: la tabla por pliegue como imagen (para el informe)
fig, ejes = plt.subplots(len(MODELOS), 1, figsize=(11, 0.45 * (len(PLIEGUES) + 3) * len(MODELOS) + 0.8), squeeze=False)
for fila, nombre in enumerate(MODELOS):
    ax = ejes[fila, 0]; ax.axis("off")
    celdas = [[fi[0]] + [f"{v:.2f}" for v in fi[1:]] for fi in TABLAS[nombre]]
    t = ax.table(cellText=celdas, colLabels=["Pliegue", "Recall Men.", "Recall Gli.", "Recall Pit.", "Precision", "F1", "Exactitud", "AUC"],
                 loc="center", cellLoc="center"); t.scale(1, 1.3)
    ax.set_title(f"{nombre}, metricas de clasificacion por pliegue (%)")
guardar_fig("grafico_5_tabla_clasificacion.png")

# Grafico 6: curvas ROC por clase (todas las imagenes de prueba juntas)
fig, ejes = plt.subplots(1, len(MODELOS), figsize=(5.5 * len(MODELOS), 4.5), squeeze=False)
for col, nombre in enumerate(MODELOS):
    ax = ejes[0, col]
    yy = np.concatenate([y[idx == k] for k in PLIEGUES]); pp = np.concatenate([RES[nombre][k]["probs_prueba"] for k in PLIEGUES])
    for c in range(3):
        if 0 < (yy == c).sum() < len(yy):
            fpr, tpr, _ = roc_curve(yy == c, pp[:, c])
            ax.plot(fpr, tpr, label=f"{CLASES[c]} (AUC {100*roc_auc_score(yy == c, pp[:, c]):.2f} %)")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8); ax.set_xlabel("1 - especificidad"); ax.set_ylabel("Sensibilidad")
    ax.set_title(f"{nombre}, curvas ROC"); ax.legend(fontsize=8)
guardar_fig("grafico_6_curvas_roc.png")


# %% Celda 5, red siamesa y recuperacion (mAP y Precision@10), igual que el articulo
class Siamesa(nn.Module):                     # capas de 400, 200 y 2 neuronas, inicializacion He
    def __init__(self, d):
        super().__init__()
        self.red = nn.Sequential(nn.Linear(d, SNN_CAPAS[0]), nn.ReLU(), nn.Linear(SNN_CAPAS[0], SNN_CAPAS[1]),
                                 nn.ReLU(), nn.Linear(SNN_CAPAS[1], 2))
        for capa in self.red:
            if isinstance(capa, nn.Linear):
                nn.init.kaiming_normal_(capa.weight, nonlinearity="relu"); nn.init.zeros_(capa.bias)
    def forward(self, x):
        return self.red(x)

def pares(yb, rng):                           # igual que getSiameseBatch.m: mitad pares iguales, mitad distintos
    i1, i2, et = [], [], []
    por_clase = [np.where(yb == c)[0] for c in range(3)]
    for _ in range(SNN_LOTE):
        if rng.random() < 0.5:
            c = rng.integers(3); a, b = rng.choice(por_clase[c], 2, replace=False); et.append(1.0)
        else:
            c1, c2 = rng.choice(3, 2, replace=False); a, b = rng.choice(por_clase[c1]), rng.choice(por_clase[c2]); et.append(0.0)
        i1.append(a); i2.append(b)
    return np.array(i1), np.array(i2), torch.tensor(et)

def entrenar_siamesa(X, yb, semilla):
    torch.manual_seed(semilla); rng = np.random.default_rng(semilla)
    red = Siamesa(X.shape[1])
    opt = torch.optim.Adam(red.parameters(), lr=SNN_TASA, betas=(0.9, 0.99))
    Xt = torch.from_numpy(X); perdidas = []
    for _ in range(SNN_ITER):
        a, b, et = pares(yb, rng)
        d = torch.sqrt(((red(Xt[a]) - red(Xt[b])) ** 2).sum(1) + 1e-6)          # distancia euclidiana en 2-D
        perdida = 0.5 * (et * d**2 + (1 - et) * torch.clamp(SNN_MARGEN - d, min=0)**2).sum()   # contrastiva (modelGradients.m)
        opt.zero_grad(); perdida.backward(); opt.step(); perdidas.append(perdida.item())
    return red, perdidas

def recuperacion(Fq, yq, Fb, yb):             # Prec@10 y AP de cada consulta (ecs. 7 a 9 del articulo)
    D = np.sqrt(np.maximum((Fq**2).sum(1)[:, None] + (Fb**2).sum(1)[None, :] - 2 * Fq @ Fb.T, 0))
    rel = yb[np.argsort(D, axis=1)] == yq[:, None]
    p10 = rel[:, :10].mean(1)
    ap = (np.cumsum(rel, 1) / np.arange(1, rel.shape[1] + 1) * rel).sum(1) / np.maximum(rel.sum(1), 1)
    return 100 * p10, 100 * ap, D

REC = {nombre: {} for nombre in MODELOS}
for nombre in MODELOS:
    for k in PLIEGUES:
        prueba = np.where(idx == k)[0]; base = np.where(idx != k)[0]
        F = RES[nombre][k]["feats"]
        if NORMALIZAR_L2:                     # por imagen, sin usar estadisticas de otras imagenes (no hay fuga)
            F = (F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)).astype(np.float32)
        red, perd = entrenar_siamesa(F[base], y[base], SEMILLA * 100 + k)
        with torch.no_grad():
            E = red(torch.from_numpy(F)).numpy()                             # todas las imagenes en 2-D
        p10, ap, D = recuperacion(E[prueba], y[prueba], E[base], y[base])
        REC[nombre][k] = {"p10": p10, "ap": ap, "E": E, "red": red, "perdida": perd, "orden": np.argsort(D, 1)[:, :10]}
        decir(f"{nombre} K={k+1}: Prec@10 {p10.mean():.2f} %, mAP {ap.mean():.2f} %")

RESUMEN = {}
for nombre in MODELOS:
    yy = np.concatenate([y[idx == k] for k in PLIEGUES])
    P10 = np.concatenate([REC[nombre][k]["p10"] for k in PLIEGUES]); AP = np.concatenate([REC[nombre][k]["ap"] for k in PLIEGUES])
    RESUMEN[nombre] = {"mAP": [AP[yy == c].mean() for c in range(3)] + [AP.mean()],
                       "P10": [P10[yy == c].mean() for c in range(3)] + [P10.mean()],
                       "mAP_pliegues": [REC[nombre][k]["ap"].mean() for k in PLIEGUES],
                       "P10_pliegues": [REC[nombre][k]["p10"].mean() for k in PLIEGUES]}
    decir(f"\nRECUPERACION, {nombre} (como la Tabla 6 del articulo)")
    decir(f"mAP     Men {RESUMEN[nombre]['mAP'][0]:.2f} | Gli {RESUMEN[nombre]['mAP'][1]:.2f} | "
          f"Pit {RESUMEN[nombre]['mAP'][2]:.2f} | Global {RESUMEN[nombre]['mAP'][3]:.2f}")
    decir(f"Prec@10 Men {RESUMEN[nombre]['P10'][0]:.2f} | Gli {RESUMEN[nombre]['P10'][1]:.2f} | "
          f"Pit {RESUMEN[nombre]['P10'][2]:.2f} | Global {RESUMEN[nombre]['P10'][3]:.2f}")
    with open(f"{RESULTADOS}/tabla_recuperacion_{nombre}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["pliegue", "mAP", "Prec@10"])
        for i, k in enumerate(PLIEGUES):
            w.writerow([f"K={k+1}", round(RESUMEN[nombre]["mAP_pliegues"][i], 2), round(RESUMEN[nombre]["P10_pliegues"][i], 2)])
        for c, nc in enumerate(CLASES + ["Global"]):
            w.writerow([nc, round(RESUMEN[nombre]["mAP"][c], 2), round(RESUMEN[nombre]["P10"][c], 2)])
decir("Articulo (Tabla 6): mAP 93.8 / 98.8 / 98.7 / 97.6   Prec@10 93.5 / 98.1 / 98.4 / 97.3")

# Resultado de cada consulta, redes siamesas entrenadas y vectores 2-D de cada pliegue
for nombre in MODELOS:
    with open(f"{RESULTADOS}/recuperacion_por_consulta_{nombre}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["imagen", "pliegue", "clase", "AP", "Prec@10"] + [f"vecino_{j+1}" for j in range(10)])
        for k in PLIEGUES:
            prueba = np.where(idx == k)[0]; base = np.where(idx != k)[0]; r = REC[nombre][k]
            for j, im in enumerate(prueba):
                w.writerow([f"{im+1}.jpg", f"K={k+1}", CLASES[y[im]], round(float(r["ap"][j]), 4), round(float(r["p10"][j]), 4)]
                           + [f"{base[v]+1}.jpg" for v in r["orden"][j]])
    torch.save({f"K={k+1}": REC[nombre][k]["red"].state_dict() for k in PLIEGUES}, f"{RESULTADOS}/siamesas_{nombre}.pt")
    np.savez_compressed(f"{RESULTADOS}/espacio2d_{nombre}.npz", pliegue=idx + 1, clase=y,
                        **{f"E_K{k+1}": REC[nombre][k]["E"] for k in PLIEGUES},
                        **{f"perdida_snn_K{k+1}": np.array(REC[nombre][k]["perdida"]) for k in PLIEGUES})
    decir(f"Guardados recuperacion_por_consulta_{nombre}.csv, siamesas_{nombre}.pt y espacio2d_{nombre}.npz")

# Grafico 7b: perdida contrastiva de la red siamesa en cada pliegue
fig, ejes = plt.subplots(1, len(MODELOS), figsize=(5.5 * len(MODELOS), 4), squeeze=False)
for col, nombre in enumerate(MODELOS):
    for k in PLIEGUES:
        ejes[0, col].plot(REC[nombre][k]["perdida"], lw=0.8, label=f"K={k+1}")
    ejes[0, col].set_title(f"{nombre}, perdida de la red siamesa"); ejes[0, col].set_xlabel("Iteracion"); ejes[0, col].set_ylabel("Perdida contrastiva"); ejes[0, col].legend(fontsize=8)
guardar_fig("grafico_7b_perdida_siamesa.png")

# Grafico 7: espacio 2-D de la red siamesa (consultas de K=1), como la Fig. 5 del articulo
k0 = PLIEGUES[0]; prueba0 = np.where(idx == k0)[0]
fig, ejes = plt.subplots(1, len(MODELOS), figsize=(5.5 * len(MODELOS), 4.5), squeeze=False)
for col, nombre in enumerate(MODELOS):
    E = REC[nombre][k0]["E"][prueba0]; ax = ejes[0, col]
    for c, (mk, color) in enumerate(zip(["*", "o", "x"], ["tab:purple", "tab:red", "tab:green"])):
        ax.scatter(E[y[prueba0] == c, 0], E[y[prueba0] == c, 1], marker=mk, s=14, c=color, label=CLASES[c], alpha=0.7)
    ax.set_title(f"{nombre}, espacio 2-D (consultas K={k0+1})"); ax.set_xlabel("Caracteristica 1"); ax.set_ylabel("Caracteristica 2"); ax.legend()
guardar_fig("grafico_7_espacio_2d.png")

# Grafico 8: ejemplo de recuperacion, una consulta por clase y sus 8 imagenes mas cercanas
base0 = np.where(idx != k0)[0]
elegidas = [int(np.where(y[prueba0] == c)[0][0]) for c in range(3)]
fig, ejes = plt.subplots(len(elegidas) * len(MODELOS), 9, figsize=(16, 2.1 * len(elegidas) * len(MODELOS)))
fila = 0
for e in elegidas:
    for nombre in MODELOS:
        q = prueba0[e]
        ejes[fila, 0].imshow(IMAGENES[q]); ejes[fila, 0].set_title(f"{nombre}\nconsulta: {CLASES[y[q]]}", fontsize=8)
        for c in range(8):
            r = base0[REC[nombre][k0]["orden"][e, c]]
            ax = ejes[fila, c + 1]; ax.imshow(IMAGENES[r])
            for borde in ax.spines.values():
                borde.set_edgecolor("green" if y[r] == y[q] else "red"); borde.set_linewidth(3)
        for ax in ejes[fila]:
            ax.set_xticks([]); ax.set_yticks([])
        fila += 1
guardar_fig("grafico_8_ejemplo_recuperacion.png")


# %% Celda 6, comparacion final (con GoogLeNet de la reproduccion en MATLAB)
COMPARA = {n: RESUMEN[n] for n in MODELOS}
GOOGLENET_DE = None                           # ruta del resultados.mat de GoogLeNet, solo si se pudo leer
v2 = sorted(glob.glob(f"{PROYECTO}/resultados/v2_imagen_semilla{SEMILLA}_*/resultados.mat")) if PROTOCOLO == "imagen" else []
if PROTOCOLO != "imagen":
    decir("Protocolo por paciente: no se incluye GoogLeNet de MATLAB porque se entreno con pliegues por imagen y no es comparable. "
          "Compara ResNet18 y MobileNetV4 entre si y con la corrida por imagen.")
elif v2:
    try:
        try:
            R = sio.loadmat(v2[-1], squeeze_me=True, struct_as_record=False)["R"]
            g_map, g_p10 = [float(v) for v in np.atleast_1d(R.snn.mAP)], [float(v) for v in np.atleast_1d(R.snn.P10)]
        except (NotImplementedError, ValueError):                         # resultados.mat en formato v7.3 (HDF5)
            import h5py
            with h5py.File(v2[-1], "r") as f:
                g_map, g_p10 = np.array(f["R/snn/mAP"]).ravel().tolist(), np.array(f["R/snn/P10"]).ravel().tolist()
        assert len(g_map) == 4 and len(g_p10) == 4
        COMPARA["GoogLeNet (MATLAB)"] = {"mAP": g_map, "P10": g_p10}
        GOOGLENET_DE = os.path.relpath(v2[-1], PROYECTO)
        decir(f"GoogLeNet tomada de la reproduccion V2: {os.path.relpath(v2[-1], PROYECTO)}")
    except Exception as e:                                                # si falla, el resto de la corrida continua sin GoogLeNet
        decir(f"AVISO: no pude leer GoogLeNet de {os.path.relpath(v2[-1], PROYECTO)} ({type(e).__name__}); sigo solo con ResNet18 y MobileNetV4.")
else:
    decir("Aun no hay resultados de la V2 de MATLAB; la comparacion se hace solo entre ResNet18 y MobileNetV4.")

# Grafico 9: mAP y Precision@10 globales (con el articulo como referencia)
nombres_c = list(COMPARA)
fig, ejes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, metrica, ref in zip(ejes, ["mAP", "P10"], [97.64, 97.31]):
    vals = [COMPARA[n][metrica][3] for n in nombres_c]
    ax.bar(nombres_c, vals, color=[COLORES.get(n, "tab:gray") for n in nombres_c])
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.2f}", ha="center", va="bottom")
    ax.axhline(ref, color="black", ls="--", lw=0.8, label=f"articulo ({ref})")
    ax.set_ylim(max(0, min(vals + [ref]) - 5), 100.5); ax.set_ylabel("%")
    ax.set_title("mAP global" if metrica == "mAP" else "Precision@10 global", fontsize=10, pad=24)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8, frameon=False)
guardar_fig("grafico_9_comparacion_recuperacion.png")

# Grafico 10: costo computacional (parametros y tiempo por imagen)
info_m = {n: RES[n][PLIEGUES[0]]["info"] for n in MODELOS}
ms_m = {n: float(np.nanmedian([RES[n][k]["ms_por_imagen"] for k in PLIEGUES])) for n in MODELOS}
min_m = {n: float(np.sum([RES[n][k]["minutos"] for k in PLIEGUES])) for n in MODELOS}
fig, ejes = plt.subplots(1, 2, figsize=(10, 4))
ejes[0].bar(list(MODELOS), [info_m[n]["parametros_totales"] / 1e6 for n in MODELOS], color=[COLORES[n] for n in MODELOS])
ejes[0].set_ylabel("Millones de parametros"); ejes[0].set_title("Tamano del modelo")
ejes[1].bar(list(MODELOS), [ms_m[n] for n in MODELOS], color=[COLORES[n] for n in MODELOS])
for i, n in enumerate(MODELOS):
    ejes[1].text(i, ms_m[n], f"{ms_m[n]:.1f} ms", ha="center", va="bottom")
ejes[1].set_ylabel("Milisegundos por imagen (mediana)"); ejes[1].set_title("Tiempo de extraccion")
guardar_fig("grafico_10_costo_computacional.png")
for n in MODELOS:
    decir(f"{n}: {info_m[n]['parametros_totales']/1e6:.2f} M parametros, {ms_m[n]:.2f} ms por imagen, "
          f"{min_m[n]:.1f} min de entrenamiento en total")


# %% Celda 7, registro de la ejecucion (todo queda anotado)
import sklearn, torchvision
SCRIPT = os.path.abspath(__file__) if "__file__" in globals() else f"{SALIDA}/{NOMBRE_SCRIPT}"   # el archivo que se esta ejecutando
if os.path.exists(SCRIPT):
    shutil.copy(SCRIPT, f"{RESULTADOS}/codigo_usado.py"); decir("Copia del codigo guardada.")
else:
    decir(f"AVISO: no encontre {SCRIPT}; guarda este archivo en la carpeta experimento_propio.")

config = {
    "fecha": datetime.now().isoformat(timespec="seconds"), "modo_prueba": MODO_PRUEBA,
    "modelos": MODELOS, "bloques_entrenables": BLOQUES_ENTRENABLES, "info_modelos": info_m,
    "protocolo": PROTOCOLO, "pliegues": [k + 1 for k in PLIEGUES], "pliegues_de": ORIGEN_PLIEGUES, "fuga_por_paciente": FUGA,
    "googlenet_de": GOOGLENET_DE,
    "entrenamiento": {"optimizador": "Adam", "epocas": EPOCAS, "lote": LOTE, "tasa": TASA, "factor_capa_nueva": FACTOR_CAPA_NUEVA,
                      "max_imagenes_entrenamiento": MAX_ENTRENAMIENTO},
    "siamesa": {"capas": list(SNN_CAPAS) + [2], "iteraciones": SNN_ITER, "lote_pares": SNN_LOTE, "tasa": SNN_TASA, "margen": SNN_MARGEN, "normalizacion_l2": NORMALIZAR_L2},
    "clasificacion": {n: {fi[0]: dict(zip(COLUMNAS, [round(v, 2) for v in fi[1:]])) for fi in TABLAS[n]} for n in MODELOS},
    "recuperacion": RESUMEN, "ms_por_imagen": ms_m, "minutos_entrenamiento": min_m,
    "minutos_totales": round((time.time() - T_INICIO) / 60, 1), "dispositivo": str(device),
    "equipo": {"procesador": platform.processor(), "sistema": platform.platform()},
    "versiones": {"python": platform.python_version(), "torch": torch.__version__, "timm": timm.__version__,
                  "torchvision": torchvision.__version__, "sklearn": sklearn.__version__},
}
with open(f"{RESULTADOS}/config.json", "w", encoding="utf-8") as f:
    json.dump(config, f, indent=2, ensure_ascii=False, default=float)

bitacora = f"{BASE_RES}/bitacora_python.csv"           # una fila por modelo y por ejecucion; nunca se borra
nueva = not os.path.exists(bitacora)
with open(bitacora, "a", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    if nueva:
        w.writerow(["fecha", "modo_prueba", "protocolo", "modelo", "bloques_entrenables", "porcentaje_entrenable", "epocas", "pliegues"]
                   + [f"{c}_media" for c in COLUMNAS] + ["mAP_global", "P10_global", "ms_por_imagen", "minutos_entrenamiento", "carpeta"])
    for n in MODELOS:
        media = TABLAS[n][-2][1:]
        w.writerow([config["fecha"], MODO_PRUEBA, PROTOCOLO, n, BLOQUES_ENTRENABLES, info_m[n]["porcentaje_entrenable"], EPOCAS, len(PLIEGUES)]
                   + [round(v, 2) for v in media]
                   + [round(RESUMEN[n]["mAP"][3], 2), round(RESUMEN[n]["P10"][3], 2), round(ms_m[n], 2), round(min_m[n], 1),
                      os.path.basename(RESULTADOS)])
decir(f"Fila(s) agregada(s) a {bitacora}")
decir(f"Fin: {datetime.now():%d/%m/%Y %H:%M:%S} | todo guardado en {RESULTADOS}")


# %% Celda 8 (opcional), demostracion: elegir una imagen, clasificarla y recuperar las mas parecidas
# Usa el modelo del pliegue que NO vio esa imagen al entrenar.
from tkinter import Tk, filedialog
raiz = Tk(); raiz.withdraw(); raiz.attributes("-topmost", True)
ruta = filedialog.askopenfilename(title="Elige una imagen de la carpeta DATASET", initialdir=f"{PROYECTO}/DATASET",
                                  filetypes=[("Imagenes", "*.jpg")])
raiz.destroy()
assert ruta, "No elegiste ninguna imagen"
q = int(os.path.splitext(os.path.basename(ruta))[0]) - 1        # 1.jpg -> imagen 0
k = int(idx[q])
assert k in PLIEGUES, f"Esa imagen es de prueba en K={k+1}, que no se entreno en esta ejecucion."
base = np.where(idx != k)[0]

fig, ejes = plt.subplots(len(MODELOS), 9, figsize=(16, 2.4 * len(MODELOS)), squeeze=False)
for fila, nombre in enumerate(MODELOS):
    modelo, _ = crear_modelo(MODELOS[nombre], BLOQUES_ENTRENABLES)
    modelo.load_state_dict(RES[nombre][k]["estado"])
    probs, _, _ = predecir(modelo, np.array([q]))
    c = int(probs[0].argmax())
    E = REC[nombre][k]["E"]
    cercanas = base[np.argsort(((E[base] - E[q]) ** 2).sum(1))[:8]]
    decir(f"Demo {nombre}: imagen {q+1}.jpg (real: {CLASES[y[q]]}, prueba en K={k+1}) -> "
          f"predicha {CLASES[c]} con {100*probs[0, c]:.1f} %")
    ejes[fila, 0].imshow(IMAGENES[q])
    ejes[fila, 0].set_title(f"{nombre}\nreal: {CLASES[y[q]]}\npredicha: {CLASES[c]} ({100*probs[0, c]:.1f} %)", fontsize=8)
    for j, r in enumerate(cercanas):
        ax = ejes[fila, j + 1]; ax.imshow(IMAGENES[r]); ax.set_title(CLASES[y[r]], fontsize=8)
        for borde in ax.spines.values():
            borde.set_edgecolor("green" if y[r] == y[q] else "red"); borde.set_linewidth(3)
    for ax in ejes[fila]:
        ax.set_xticks([]); ax.set_yticks([])
guardar_fig(f"demo_imagen_{q+1}.png")
