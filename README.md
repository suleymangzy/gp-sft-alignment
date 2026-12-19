# GP-SFT Alignment

**Genetik Programlama Destekli Tabakalı SFT Veri Seçimi ve Çift Ölçekli Deneysel Hizalama Mimarisi** başlıklı yüksek lisans araştırma projesinin Python kod tabanı.

## Mimari

| Aşama | Açıklama | Model |
|---|---|---|
| Ön işleme | Gömme + K-Means (M=20), 6 öznitelik (L_x, L_y, PPL, IFD, H_y, D_div), %1–%99 kırpma, min-max | `BAAI/bge-small-en-v1.5` |
| GP evrimi | Veri seçim skoru fonksiyonu evrimi (DEAP); proxy mikro-SFT ile çok sadakatli değerlendirme | `Qwen/Qwen2.5-0.5B` |
| Hedef SFT | 4-bit QLoRA, 4 model: Rand1k, IFD1k, GP-Top1k, GP-Strat1k | `Qwen/Qwen2.5-3B` |
| Hizalama | GRPO ve DPO / R-DPO (uzunluk cezalı) | ödül: `Ray2333/GRM-gemma2-2B-rewardmodel-ft` |
| Değerlendirme | Kayıp eğrileri, uzunluk, D_KL, ikili hakem LC Win-Rate | Prometheus-2-7B veya GPT-4o |

```
configs/config.yaml   tüm hiperparametreler, yollar, model adları
Datasets/             tek ham veri kökü (Git'e eklenmez)
data/processed/       işlenmiş öznitelik/seçim çıktıları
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

PyCharm: *Settings → Project → Python Interpreter* ile `.venv` seçin. CUDA'lı torch ve GPU paketleri için aşağıdaki *Yerel GPU* bölümüne bakın.

## Veri Setleri

Veri yolları `configs/config.yaml` içindeki `data` bölümünden tek merkezden okunur; tek veri kökü `Datasets/` klasörüdür (Git'e eklenmez; `GP_SFT_DATA_ROOT` ile değiştirilebilir). `src/utils/data_loader.py` format otomatik algılar (`save_to_disk` Arrow, Parquet, JSON/JSONL, CSV). Klasör yoksa/boşsa ve `data.allow_hf_download: true` ise yalnızca gerekli dosyalar (`hf_patterns`) Hugging Face Hub'dan `Datasets/<dir>/` altına indirilir; aksi halde açıklayıcı bir `FileNotFoundError` verilir.

| Anahtar | `Datasets/` klasörü | SFT split |
|---|---|---|
| `alpaca_cleaned` | `yahma-alpaca-cleaned/` | `train` |
| `no_robots` | `HuggingFaceH4-no_robots/` | `train_sft` (test: `test_sft`) |
| `ultrafeedback_binarized` | `HuggingFaceH4-ultrafeedback_binarized/` | `train_sft` (tercih: `train_prefs`) |
| `mt_bench_prompts` | `HuggingFaceH4-mt_bench_prompts/` | `train` |

Split adı dosya adından çıkarılır (`train_sft-00000-of-00001.parquet` → `train_sft`); öneksiz dosyalar `train` sayılır. Hub'dan inen `train`/`test` adları `*_sft` isteklerine otomatik eşlenir.

```python
from src.utils.config_loader import ConfigLoader
from src.utils.data_loader import build_candidate_pool, load_val_test_splits

cfg = ConfigLoader()                      # yerel ortam otomatik algılanır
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

Eksik veri setleri `allow_hf_download` ile Hub'dan `Datasets/` altına indirilir.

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
python -m src.training.sft_trainer --resume                  # 4 SFT modeli (QLoRA)
python -m src.training.dpo_trainer --resume                  # DPO + R-DPO (IFD1k, GP-Strat1k)
python -m src.training.grpo_trainer --resume                 # GRPO (donmuş 4-bit GRM ödül modeli)
```

- Eğitim döngüleri TRL yerine özel PyTorch + PEFT döngüleridir (CPU'da küçük modelle test edilebilir); referans politika, SFT adaptörünün dondurulmuş kopyasıdır.
- R-DPO: sigmoid argümanına `-α(|y_w|-|y_l|)` eklenir (`alignment.r_dpo.alpha`).
- Değerlendirme: `generation.py` (greedy yanıt, uzunluk, token-level D_KL, VRAM/süre) ve `llm_judge.py` (Prometheus veya GPT-4o, (A,B)/(B,A) değişimli, Length-Controlled Win-Rate; sadeleştirilmiş AlpacaEval-tarzı lojistik düzeltme). `OPENAI_API_KEY` yalnızca GPT-4o için gerekir.

## Yerel GPU ile Çalıştırma (RTX 4060 Laptop, 8 GB)

Tüm eğitim yerelde `.venv` içinde çalışır; Colab/Drive gerekmez. CUDA'lı PyTorch ve GPU paketleri:

```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install transformers peft accelerate bitsandbytes sentence-transformers openai huggingface_hub
```

Komut satırından uçtan uca çalıştırma (her adım `--resume` ile kaldığı yerden devam eder):

```powershell
python -m src.preprocessing.pipeline
python -m src.gp.evolution --resume
python -m src.training.sft_trainer --resume
python -m src.training.dpo_trainer --resume
python -m src.training.grpo_trainer --resume
```

8 GB VRAM için `config.yaml`'daki profil: ödül modeli `Ray2333/GRM-gemma2-2B-rewardmodel-ft` (8B yerine; 4-bit), `preprocessing.max_samples_per_source=20000`, DPO/GRPO için `max_steps` sınırı ve küçük mikro-batch'ler. Daha büyük GPU'da bu değerleri `null` / orijinal değerlere (ödül modeli `GRM-Llama3-8B-rewardmodel-ft`) yükseltin.

> Not: Qwen taban modellerinin Hub adları `Qwen/Qwen2.5-0.5B` ve `Qwen/Qwen2.5-3B`'dir (`-Base` soneki yoktur).

Notebook'lar PyCharm'ın yerel Jupyter çekirdeğiyle (`.venv`) açılır; başlangıç hücresi proje kökünü otomatik bulur. Varsayılan hakem `evaluation.judge.backend: prometheus_local` ile seçilen 4-bit Prometheus-2-7B'dir. Model önbellekte yoksa ilk kullanımda internet ve yaklaşık 14,5 GB indirme gerekir. GPT-4o için backend'i `openai` yapın ve `OPENAI_API_KEY` ayarlayın; API kullanımı ücretlidir.

`05_evaluation_and_plots.ipynb` sekiz karşılaştırmayı her iki istem kümesinde ve iki yanıt sıralamasında değerlendirir; yerel GPU'da uzun sürebilir. Ara kararlar önbellekte saklanır. Geçersiz Prometheus çıktıları uyarıyla beraberlik sayılır; çıktı sınırı `evaluation.judge.max_new_tokens` ile ayarlanır.

## Notebook Çalıştırma Sırası

1. `00_environment_check.ipynb` — GPU/VRAM ve veri yolu doğrulaması
2. `01_preprocess_features.ipynb` — K-Means (M=20) ve 6 öznitelik matrisi
3. `02_gp_evolution.ipynb` — GP evrimi, Pareto diz noktası, seçilen 1k setler
4. `03_sft_comparison_3b.ipynb` — 4 SFT modelinin eğitimi ve kıyaslaması
5. `04_alignment_grpo_dpo.ipynb` — GRPO vs. DPO/R-DPO
6. `05_evaluation_and_plots.ipynb` — metrikler, hakem LC Win-Rate, grafikler

> Her notebook `src/` modüllerini içe aktarır, tabloları (`.csv/.json`) ve grafikleri (300 DPI `.png`) `outputs/` altına yazar. Süreç kesilirse aynı hücreyi yeniden çalıştırın: tamamlanan adımlar atlanır, yarım kalanlar checkpoint'ten (`resume=True`) devam eder.
