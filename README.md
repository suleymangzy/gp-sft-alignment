# GP-SFT Alignment

**Genetik Programlama Destekli Tabakalı SFT Veri Seçimi ve Çift Ölçekli Deneysel Hizalama Mimarisi** başlıklı yüksek lisans araştırma projesinin Python kod tabanı.

## Mimari

| Aşama | Açıklama | Model |
|---|---|---|
| Ön işleme | Gömme + K-Means (M=20), 6 öznitelik (L_x, L_y, PPL, IFD, H_y, D_div), %1–%99 kırpma, min-max | `BAAI/bge-small-en-v1.5` |
| GP evrimi | Veri seçim skoru fonksiyonu evrimi (DEAP); proxy mikro-SFT ile çok sadakatli değerlendirme | `Qwen/Qwen2.5-0.5B-Base` |
| Hedef SFT | 4-bit QLoRA, 5 model: Full, Rand1k, IFD1k, GP-Top1k, GP-Strat1k | `Qwen/Qwen2.5-3B-Base` |
| Hizalama | GRPO ve DPO / R-DPO (uzunluk cezalı) | ödül: `Ray2333/GRM-Llama3-8B-rewardmodel-ft` |
| Değerlendirme | Kayıp eğrileri, uzunluk, D_KL, GPT-4o LC Win-Rate | — |

```
configs/config.yaml   tüm hiperparametreler, yollar, model adları
data/raw/, data/processed/   ham (opsiyonel) ve işlenmiş veri
src/{utils,preprocessing,gp,training,evaluation}/   kaynak kod
notebooks/            00–05 çalıştırma notebook'ları
outputs/              checkpoints, figures, tables, logs
tests/                birim testleri
```

## PyCharm `.venv` Kurulumu (Python 3.11)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-local.txt
Copy-Item .env.example .env   # anahtarları doldurun
python -m pytest -q
```

PyCharm: *Settings → Project → Python Interpreter* ile `.venv` seçin. GPU bağımlılıkları (`requirements.txt`) yalnızca Colab'da kurulur.

## Veri Setleri

Veri yolları `configs/config.yaml` içindeki `data` bölümünden tek merkezden okunur. `src/utils/data_loader.py` her veri seti için şu sırayı dener (format otomatik algılanır: `save_to_disk` Arrow, Parquet, JSON/JSONL, CSV):

1. `data/raw/<local_dir>/` — manuel yerleştirilen veri (`GP_SFT_DATA_ROOT` ile kök değiştirilebilir)
2. `Datasets/<fallback_dir>/` — projedeki mevcut indirilmiş kopyalar (Git'e eklenmez)
3. Hugging Face Hub — yalnızca `data.allow_hf_download: true` veya `allow_download=True` ise; indirilen veri `data/raw/<local_dir>/` altına `save_to_disk` ile kaydedilir. Aksi halde açıklayıcı bir `FileNotFoundError` verilir.

| Anahtar | `data/raw/` klasörü | Yedek (`Datasets/`) | SFT split |
|---|---|---|---|
| `alpaca_cleaned` | `alpaca_cleaned/` | `yahma-alpaca-cleaned/` | `train` |
| `no_robots` | `no_robots/` | `HuggingFaceH4-no_robots/` | `train_sft` (test: `test_sft`) |
| `ultrafeedback_binarized` | `ultrafeedback_binarized/` | `HuggingFaceH4-ultrafeedback_binarized/` | `train_sft` (tercih: `train_prefs`) |
| `mt_bench_prompts` | `mt_bench_prompts/` | `HuggingFaceH4-mt_bench_prompts/` | `train` |

Split adı dosya adından çıkarılır (`train_sft-00000-of-00001.parquet` → `train_sft`); öneksiz dosyalar `train` sayılır. Hub'dan inen `train`/`test` adları `*_sft` isteklerine otomatik eşlenir.

```python
from src.utils.config_loader import ConfigLoader
from src.utils.data_loader import build_candidate_pool, load_val_test_splits

cfg = ConfigLoader()                      # yerel / Colab otomatik algılanır
pool = build_candidate_pool(cfg)          # id, source, category, prompt, response
d_val, d_test = load_val_test_splits(cfg) # no_robots test: 250 tabakalı doğrulama + ayrık test
```

## Ön İşleme Çıktıları (`data/processed/`)

```python
from src.preprocessing.clustering import run_clustering
from src.preprocessing.feature_extraction import run_feature_pipeline

clusters = run_clustering(pool["prompt"], ids=pool["id"], config=cfg)   # clustering.npz
raw, norm, paths = run_feature_pipeline(
    pool["id"], pool["prompt"], pool["response"], clusters.d_cos, cfg
)  # features_raw.parquet, features_normalized.parquet, normalization_stats.json
```

Öznitelikler: `L_x, L_y, PPL, IFD, H_y, D_div`. `IFD = CE(y|x)/CE(y)` için koşulsuz `CE(y)`, yanıt üzerinde ayrı bir ileri yayılım gerektirir; bu nedenle örnek başına iki ileri yayılım yapılır. `H_y`, modelin yanıt konumlarındaki ortalama tahmin entropisidir.

Colab'da Drive'a yüklenen veri için `data/raw/` altını Drive'daki proje köküne (`COLAB_DRIVE_ROOT`) yerleştirmeniz yeterlidir.

## Genetik Programlama (`src/gp/`)

```bash
python -m src.gp.evolution            # sıfırdan (GPU + transformers/peft gerekir)
python -m src.gp.evolution --resume   # son nesil checkpoint'inden devam
```

- Birey = 6 özniteliğin skor fonksiyonu; fenotip = 20 kümeden en yüksek skorlu 50'şer örnek (1.000).
- Çok sadakatli değerlendirme: Aşama A (20 adım, 50 örnek) → üst %50 için Aşama B (60 adım, D_val-250, 10 kategori kayıp vektörü). Elenenler en kötü terfi vektörüyle cezalandırılır.
- Ebeveyn seçimi Double ε-Lexicase (MAD ε, eşitlikte en küçük ağaç); nihai f_GP*, (ortalama kayıp, boyut) Pareto cephesindeki minimal karmaşıklıklı diz noktasıdır.
- Önbellek: SHA-256 (birebir) + Jaccard ≥ 0.95 (yaklaşık tekrar). Checkpoint'ler `outputs/checkpoints/gp/` altında.
- Çıktılar: `data/processed/{f_gp_star.json, d_gp_1k.parquet, d_gp_top1k.parquet}`, `outputs/tables/{gp_pareto_front,gp_evolution_history}.csv`.

## Eğitim ve Değerlendirme (`src/training/`, `src/evaluation/`)

```bash
python -m src.training.sft_trainer --resume                  # 5 SFT modeli (QLoRA)
python -m src.training.dpo_trainer --resume                  # DPO + R-DPO (IFD1k, GP-Strat1k)
python -m src.training.grpo_trainer --resume                 # GRPO (donmuş 4-bit GRM ödül modeli)
```

- Eğitim döngüleri TRL yerine özel PyTorch + PEFT döngüleridir (CPU'da küçük modelle test edilebilir); referans politika, SFT adaptörünün dondurulmuş kopyasıdır.
- R-DPO: sigmoid argümanına `-α(|y_w|-|y_l|)` eklenir (`alignment.r_dpo.alpha`).
- Değerlendirme: `generation.py` (greedy yanıt, uzunluk, token-level D_KL, VRAM/süre) ve `llm_judge.py` (GPT-4o, (A,B)/(B,A) değişimli, Length-Controlled Win-Rate; sadeleştirilmiş AlpacaEval-tarzı lojistik düzeltme). `OPENAI_API_KEY` gerekir.

## Colab External Jupyter Server Bağlantısı

1. Colab'da yeni bir notebook açın, **Runtime → Change runtime type** ile GPU (A100/L4) seçin.
2. Colab'da Jupyter sunucusunu ve tüneli başlatın (ör. `jupyter notebook --no-browser --port 8888` + `cloudflared`/`ngrok`), çıkan token'lı URL'yi kopyalayın.
3. PyCharm'da notebook'u açın → sağ üstte **Configured Server** → **Managed/Configured Server → Configure Jupyter Server** → *Connect to Jupyter server using URL* alanına URL'yi yapıştırın.
4. Colab'da Drive'ı bağlayıp projeyi kurun:
   ```python
   from google.colab import drive; drive.mount("/content/drive")
   %cd /content/drive/MyDrive/gp-sft-alignment
   !pip install -r requirements.txt
   ```
5. `.env` içindeki `COLAB_DRIVE_ROOT`, `HF_TOKEN`, `OPENAI_API_KEY` değerlerini Colab ortamında tanımlayın.

## Notebook Çalıştırma Sırası

1. `00_colab_setup_check.ipynb` — GPU/VRAM, Drive ve veri yolu doğrulaması
2. `01_preprocess_features.ipynb` — K-Means (M=20) ve 6 öznitelik matrisi
3. `02_gp_evolution.ipynb` — GP evrimi, Pareto diz noktası, seçilen 1k setler
4. `03_sft_comparison_3b.ipynb` — 5 SFT modelinin eğitimi ve kıyaslaması
5. `04_alignment_grpo_dpo.ipynb` — GRPO vs. DPO/R-DPO
6. `05_evaluation_and_plots.ipynb` — metrikler, GPT-4o LC Win-Rate, grafikler

> Her notebook `src/` modüllerini içe aktarır, tabloları (`.csv/.json`) ve grafikleri (300 DPI `.png`) `outputs/` altına yazar (Colab'da bu klasör Drive'dadır). Bağlantı koparsa aynı hücreyi yeniden çalıştırın: tamamlanan adımlar atlanır, yarım kalanlar checkpoint'ten (`resume=True`) devam eder.
