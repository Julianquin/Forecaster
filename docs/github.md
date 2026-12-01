# Subir el repo a GitHub y continuar en otra máquina

## 1. Crear el repositorio en GitHub (una vez)
1. Entrar a https://github.com/new
2. Nombre: `Forecaster` · Visibilidad: **Private** (recomendado: producto comercial).
3. **No** marcar "Add a README", ".gitignore" ni licencia (el repo local ya los tiene).
4. Crear y copiar la URL (`git@github.com:Julianquin/Forecaster.git` o la HTTPS).

## 2. Autenticación (elegir una)
**SSH (recomendado):**
```bash
ssh-keygen -t ed25519 -C "<tu correo de GitHub>"
cat ~/.ssh/id_ed25519.pub        # copiar y pegar en GitHub → Settings → SSH and GPG keys
ssh -T git@github.com            # debe responder "Hi <usuario>!"
```
**HTTPS:** crear un *Personal access token* (Settings → Developer settings → Fine-grained
tokens, permiso Contents: read/write sobre el repo) y usarlo como contraseña al hacer push.

## 3. Subir desde esta máquina
```bash
cd ~/proyectos/Forecaster
git config user.name  "<tu nombre>"            # si no está configurado
git config user.email "<tu correo de GitHub>"
git remote add origin git@github.com:Julianquin/Forecaster.git
git push -u origin main
```
Qué se sube: código, docs, config, tests y tablas de resultados (`reports/benchmarks/`).
Qué **no** se sube (por `.gitignore`): `.venv/`, `data/` (12 GB de datos crudos +
interim), `models/`, `.env`.

## 4. Continuar en la máquina con GPU (RTX 5090)
```bash
git clone git@github.com:Julianquin/Forecaster.git
cd Forecaster
python3 -m venv .venv && .venv/bin/pip install -U pip
make setup-gpu        # PyTorch con CUDA 12.8 (necesario para Blackwell) + extras
```
- **Datos (no están en git).** Opción recomendada: copiar solo los Parquet procesados
  (`data/interim`, ~190 MB comprimido). En la máquina de origen:
  ```bash
  tar -czf ~/forecaster_data_interim_<fecha>.tar.gz \
      --exclude='data/interim/.duckdb_tmp' --exclude='data/interim/favorita/extracted' data/interim
  ```
  Llevar el archivo (USB / OneDrive / Drive) y en la máquina nueva, desde la raíz del repo:
  ```bash
  tar -xzf /ruta/forecaster_data_interim_<fecha>.tar.gz     # crea data/interim/...
  make demo-data                                             # datos sintéticos
  ```
  Los cargadores (`load_m5`, `load_favorita`, `load_walmart`, `load_electricity`, `load_m4`)
  leen directo de `data/interim` sin necesitar los CSV crudos.
  Alternativa: copiar `data/raw/DATA FORECAST/` (12 GB) y correr `make ingest` (~15 min);
  es necesario solo para reingerir o para M4 Monthly/Quarterly/Yearly (aún no ingeridos).
- Verificar: `make test` y
  `.venv/bin/python -c "from forecaster.core.device import device_info; print(device_info())"`
  → debe mostrar `device: cuda` y `sm_120`.
- Driver NVIDIA: en Windows + WSL2 basta el driver de Windows actualizado (no instalar driver
  dentro de WSL). En Linux nativo: driver ≥ 570.

## 5. Flujo diario entre máquinas
```bash
git pull                     # al empezar
git add -A && git commit -m "..." && git push   # al terminar
```
Al cerrar cada sesión: actualizar `docs/bitacora.md` y "Estado actual" en `CLAUDE.md`.
