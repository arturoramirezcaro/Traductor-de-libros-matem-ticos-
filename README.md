# Pipeline de Conversión y Traducción de Libros Matemáticos PDF a Markdown + LaTeX

Flujo automatizado en Python para transcribir capítulos académicos de **matemáticas y estadística** (con ecuaciones, matrices, demostraciones y tablas) desde archivos PDF a **Markdown + LaTeX** de forma **100% local con Marker (`marker-pdf`)** y traducirlos al español técnico con **Gemini API**, glosario terminológico, caché reanudable y validación automática.

---

## 1. Estructura del Proyecto

```text
Traductor-de-libros-matem-ticos-/
├── Capitulos Originales/          # Entrada (solo lectura): cap1.pdf ... cap10.pdf
├── Capitulos Traducidos/          # Salida generada por el pipeline
│   ├── cap1_es.md                 # Capítulos finales traducidos y validados en español
│   ├── ...
│   ├── libro_completo_es.md       # Libro unificado en orden natural (al usar --merge)
│   ├── en/                        # Transcripciones completas en inglés generadas por Marker
│   │   ├── cap1.md
│   │   └── ...
│   ├── images/                    # Figuras extraídas opcionalmente (al usar --extract-images)
│   └── .cache/                    # Caché aislada por capítulo para reanudación de traducción
│       └── cap1/
│           ├── translate_meta.json # Hash SHA-256 de en/cap1.md para consistencia de caché
│           └── es_batch_001.md    # Fragmentos traducidos al español
├── .venv/                         # Entorno virtual aislado (Python 3.13 + Marker + llama.cpp)
├── .env                           # Configuración local privada (GEMINI_API_KEY, modos, hilos)
├── .env.example                   # Plantilla pública de variables de entorno
├── .gitignore                     # Excluye .env, .venv/ y salidas generadas
├── glosario.json                  # Diccionario técnico EN -> ES inyectado en la traducción
├── pipeline.py                    # Script principal del flujo de trabajo
├── requirements.txt               # Dependencias: marker-pdf, pymupdf, google-genai, python-dotenv
└── README.md                      # Documentación general, arquitectura y referencia de comandos
```

---

## 2. Flujo de Trabajo (4 Fases)

```text
Capitulos Originales/capX.pdf
        │
        │  [Fase 1: Extracción Local - Marker] (0 llamadas a Gemini API, sin límites de cuota)
        │  Indra ONNX (layout/prosa) + Surya 2.5 VLM (ecuaciones, matrices y tablas)
        ▼
Capitulos Traducidos/en/capX.md
        │
        │  [Fase 2: Traducción - Gemini API] Divide en fragmentos seguros (~9,000 chars)
        │  sin cortar bloques LaTeX y traduce en paralelo aplicando glosario.json
        ▼
Capitulos Traducidos/.cache/capX/es_batch_001..N.md
        │
        │  [Fase 3: Limpieza y Validación] Normaliza artefactos (\hfill, matrices >10 cols,
        │  \tag, Unicode ajeno) y verifica balance de $, $$, \begin..\end y conteo EN vs ES
        ▼
Capitulos Traducidos/capX_es.md  ──[Fase 4: --merge]──▶  libro_completo_es.md
```

### Ventajas de esta arquitectura (Marker local + Gemini texto)
* **Sin cuellos de botella ni cuotas en el OCR:** la tarea más pesada (convertir páginas con matrices y ecuaciones a LaTeX) ocurre localmente en tu GPU/CPU con **Marker 2.2 + Surya 2.5**, sin gastar peticiones de Gemini API ni sufrir errores `429`.
* **Traducción rápida y económica:** Gemini solo recibe texto Markdown ya estructurado, por lo que puedes usar modelos rápidos con cuota amplia (como `gemini-3.5-flash-lite` o `gemini-3.1-flash-lite`).
* **Caché inteligente por hash SHA-256:** cada fragmento traducido se guarda atómicamente en `.cache/<cap>/es_batch_XXX.md`. Si se interrumpe la red, retoma exactamente donde quedó; si re-extraes `en/capX.md`, detecta el nuevo hash y actualiza la caché automáticamente.
* **Soporte automático en Windows / GPUs de 4 GB:** `pipeline.py` descarga automáticamente `llama-server.exe` (Vulkan/CPU) dentro de `.venv/llama_cpp/` si no está instalado y configura parámetros seguros de VRAM.

---

## 3. Modos de Transcripción de Marker (`--marker-mode`)

| Modo | Velocidad | Cuándo usarlo |
| :--- | :--- | :--- |
| **`balanced`** *(por defecto)* | Media-Alta | **Recomendado para libros matemáticos.** Usa texto embebido + Indra ONNX en prosa limpia y enruta ecuaciones, matrices y tablas a **Surya 2.5 VLM** para generar LaTeX exacto (`bmatrix`, `aligned`, fracciones). |
| **`accurate`** | Media | Ejecuta Surya 2.5 VLM a página completa en todas las páginas. Ideal para PDFs escaneados antiguos o con fuentes corruptas. |
| **`fast`** | Muy alta | Usa únicamente modelos ONNX en proceso (sin servidor VLM). Útil para capítulos con poca matemática matricial. |
| **`no_ocr`** | Instantánea | Extrae solo la capa de texto digital del PDF ordenando el layout con ONNX, sin OCR visual. |

---

## 4. Instalación y Configuración (Windows)

> **Importante:** usa **Python 3.12 o 3.13** para crear `.venv` (las librerías ONNX/científicas aún no publican ruedas precompiladas para Python 3.15).

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edita `.env` con tu `GEMINI_API_KEY` (únicamente requerida cuando ejecutes la traducción; `--step extract` funciona 100% sin conexión ni clave de API).

---

## 5. Comandos de Uso

Ver resumen de capítulos, páginas, modo de Marker y estado de caché sin ejecutar modelos:
```powershell
.\.venv\Scripts\python.exe pipeline.py --dry-run
```

Ejecutar **solo la transcripción local con Marker** (sin gastar Gemini API):
```powershell
.\.venv\Scripts\python.exe pipeline.py --chapters cap1 --step extract
```

Hacer una prueba rápida con las primeras 2 páginas (o un rango específico como `0-3`):
```powershell
.\.venv\Scripts\python.exe pipeline.py --chapters cap1 --step extract --max-pages 2
.\.venv\Scripts\python.exe pipeline.py --chapters cap1 --step extract --page-range "0-3"
```
La transcripción queda marcada como parcial: al ejecutar después el capítulo completo se vuelve a extraer. Si ya existe una transcripción completa, estas opciones no la sustituyen (usa `--force`).

Ejecutar **solo la traducción** sobre un capítulo ya transcrito en `Capitulos Traducidos/en/cap1.md`:
```powershell
.\.venv\Scripts\python.exe pipeline.py --chapters cap1 --step translate
```

Procesar un capítulo completo de principio a fin (Marker local + traducción Gemini + validación):
```powershell
.\.venv\Scripts\python.exe pipeline.py --chapters cap2
```

Extraer sin figuras/diagramas (por defecto las figuras sí se guardan en `Capitulos Traducidos/images/<cap>/`):
```powershell
.\.venv\Scripts\python.exe pipeline.py --chapters cap2 --no-images
```

Validar balance LaTeX y caracteres Unicode en los capítulos existentes:
```powershell
.\.venv\Scripts\python.exe pipeline.py --validate-only
```

Limpiar artefactos automáticamente (centrado formal de tablas, LaTeX, Unicode), revalidar y exportar PDF formal con **Times New Roman** y estilo `booktabs`:
```powershell
.\.venv\Scripts\python.exe pipeline.py --repair --export-pdf
```

Unir todos los capítulos traducidos hasta el momento en `libro_completo_es.md`:
```powershell
.\.venv\Scripts\python.exe pipeline.py --step translate --chapters cap1 --merge
```

Reprocesar un capítulo ignorando la caché previa:
```powershell
.\.venv\Scripts\python.exe pipeline.py --chapters cap2 --force
```

Ejecutar las pruebas (no requieren Marker, GPU ni clave de API):
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## 6. Visualización y Exportación (RStudio, VS Code, Obsidian)

* **Obsidian / VS Code:** abre `Capitulos Traducidos/cap1_es.md` con vista previa Markdown (`Ctrl + Shift + V` en VS Code) o abre `Capitulos Traducidos` como bóveda en Obsidian para renderizado KaTeX/MathJax nativo.
* **RStudio (HTML / Quarto PDF):** abre `cap1_es.md` y pulsa **`Preview`** (`Ctrl + Shift + K`). Si exportas a PDF final con Pandoc/Quarto, se recomienda el motor **`xelatex`** para soporte tipográfico completo en español.
