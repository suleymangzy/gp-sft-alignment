# GP-SFT Alignment: Proje, Yöntem ve Deney Sonuçları Raporu

**Durum tarihi:** 20 Aralık 2026

**Proje:** Genetik Programlama Destekli Tabakalı SFT Veri Seçimi ve Çift Ölçekli Deneysel Hizalama Mimarisi

**Raporun kapsamı:** Mevcut kod, yapılandırma, tamamlanmış deneyler ve kaydedilmiş sonuçlar.

> **Okuma notu:** Bulgular tek bir deney düzenine, tek tohum değerine ve yerel bir otomatik hakeme aittir. Bu rapor deneysel gözlemleri kesin nedensel sonuçlardan ayırır. Ham sonuçlar, yapılandırma ve ilgili uygulama dosyaları metin içinde bağlantılanmıştır.

## 1. Yönetici özeti

Bu çalışma, büyük bir denetimli ince ayar havuzundan yalnızca 1.000 örnek seçerken **genetik programlama (GP)** ile öğrenilen bir skorun ve **küme tabanlı tabakalı seçimin**, rastgele veya Instruction-Following Difficulty (IFD) tabanlı seçime göre nasıl davrandığını araştırır. Seçilen verilerle 3 milyar parametreli bir dil modeli ince ayarlanmış, ardından iki SFT omurgası üç farklı tercih hizalama yaklaşımıyla karşılaştırılmıştır.

Gerçekleştirilen akış:

1. Üç veri kaynağından **49.493 geçerli aday örnek** oluşturuldu.
2. Adaylar semantik olarak **20 kümeye** ayrıldı ve her örnek için altı öznitelik hesaplandı.
3. 0,5B vekil model üzerinde çok sadakatli değerlendirme kullanan GP ile bir veri skorlama fonksiyonu arandı.
4. Seçilen fonksiyon `aq(H_y, IFD)` oldu; tabakalı sette her kümeden 50, toplamda **1.000 örnek** seçildi.
5. Dört 1.000 örnekli SFT varyantı ve bunları izleyen altı hizalama modeli üretildi.
6. On modelin her biri için **250 No Robots test istemi** ve **80 MT-Bench ilk tur isteminde** yanıt üretildi.
7. Sekiz hipotez çifti, yerel 4-bit Prometheus-2-7B ile iki yanıt sıralamasında değerlendirildi.

**Temel bulgu:** Bu koşuda GP-Strat1k, seçilen otomatik hakeme göre Rand1k karşısında her iki test kümesinde de düşük kazanma puanı aldı. IFD1k ve GP-Top1k karşılaştırmaları ise test kümesine, uzunluk düzeltmesine ve belirsizliğe bağlı olarak daha karmaşıktır. Dolayısıyla mevcut veriler, GP-Strat1k'nın tüm alternatiflerden genel olarak üstün olduğunu göstermemektedir.

**Önemli nüans:** GP-Strat1k'nın eğitim yanıtları ve değerlendirme sırasında ürettiği yanıtlar özellikle IFD1k'ya göre belirgin biçimde kısadır. Bu fark, veri seçiminin sonuçlarını ve hakemin tercihlerini etkileyebilecek önemli bir karıştırıcı değişkendir. Uzunluk düzeltmeli ölçüm yararlıdır; ancak basitleştirilmiş bir istatistiksel modeldir ve bu sorunu tek başına ortadan kaldırdığı varsayılmamalıdır.

## 2. Araştırma amacı ve soruları

### 2.1. Problem

Denetimli ince ayarda tüm örnekleri kullanmak; GPU belleği, işlem süresi ve enerji bakımından maliyetlidir. Sabit bir örnek bütçesi altında, hangi örneklerin daha yararlı olduğu ve seçimin çeşitli konu kümelerini kapsayıp kapsamadığı önem kazanır. Bu proje, bu sorunu ölçülebilir bir veri seçimi ve hizalama hattı olarak ele alır.

### 2.2. Ana sorular

- Öğrenilmiş bir GP skoru ve küme başına eşit örnek seçimi, 1.000 örnekli rastgele veya IFD seçimine karşı nasıl sonuç verir?
- Aynı GP skoruyla yapılan **küresel ilk 1.000** seçimi ile **20 kümeden 50'şer örnek** seçimi arasında ne fark vardır?
- GP-Strat1k ve IFD1k SFT omurgaları DPO, R-DPO ve GRPO sonrasında nasıl karşılaştırılır?
- Çıktı uzunluğu, kaynak tüketimi ve SFT omurgasından sapma karşılaştırmaların yorumunu nasıl etkiler?

### 2.3. Bu deneyin sınırı

Tam eğitim havuzuyla eğitilmiş **Full SFT modeli bu çalışmada yoktur**. Karşılaştırılan dört SFT varyantının her biri 1.000 örneklidir; bu nedenle sonuçlardan 1.000 örnekli yöntemlerin tüm veriyle eğitime karşı üstünlüğü veya kaybı çıkarılamaz.

## 3. Genel mimari

```text
Alpaca + No Robots + UltraFeedback SFT bölümleri
                       │
                       ▼
             49.493 örnekli aday havuzu
                       │
        ┌──────────────┴──────────────┐
        ▼                             ▼
 BGE gömmeleri + 20 küme      0,5B model ile 6 öznitelik
        └──────────────┬──────────────┘
                       ▼
          Kırpma + normalizasyon + GP
                       │
                       ▼
      Rand1k / IFD1k / GP-Top1k / GP-Strat1k
                       │
                       ▼
                Qwen2.5-3B QLoRA SFT
                       │
            IFD1k ve GP-Strat1k
                       │
             DPO / R-DPO / GRPO
                       │
                       ▼
       Yanıt üretimi → KL ve uzunluk → ikili hakem
                       │
                       ▼
             CSV / JSON / 300 DPI grafikler
```

Temel bileşenler:

| Konum | İşlev |
|---|---|
| [`configs/config.yaml`](configs/config.yaml) | Tohum, veri yolları, model kimlikleri ve hiperparametreler |
| [`src/utils/`](src/utils/) | Veri yükleme, ayarlar, model yardımcıları ve checkpoint işlemleri |
| [`src/preprocessing/`](src/preprocessing/) | Gömme, kümeleme, öznitelik çıkarımı ve normalizasyon |
| [`src/gp/`](src/gp/) | GP ağaçları, işleçler, vekil değerlendirme ve evrim |
| [`src/training/`](src/training/) | SFT, DPO/R-DPO ve GRPO eğitim döngüleri |
| [`src/evaluation/`](src/evaluation/) | Yanıt üretimi, metrikler, ikili hakem ve grafikler |
| [`notebooks/`](notebooks/) | Ortam kontrolünden son raporlama adımına altı notebook |
| [`outputs/tables/`](outputs/tables/) | Deney özetleri, yanıtlar ve hakem kararları |
| [`outputs/figures/`](outputs/figures/) | Deney ve tez grafikleri |

## 4. Çalışma ortamı ve deney kapsamı

| Bileşen | Kullanılan yapı |
|---|---|
| Donanım | NVIDIA GeForce RTX 4060 Laptop GPU, yaklaşık 8 GiB VRAM |
| Çalışma biçimi | Windows üzerinde yerel PyCharm/Jupyter ve `.venv` |
| Rastgelelik tohumu | `42` |
| Gömme modeli | `BAAI/bge-small-en-v1.5` |
| GP vekil modeli | `Qwen/Qwen2.5-0.5B` |
| Hedef SFT modeli | `Qwen/Qwen2.5-3B` |
| GRPO ödül modeli | `Ray2333/GRM-gemma2-2B-rewardmodel-ft`, 4-bit |
| Yerel değerlendirme hakemi | `prometheus-eval/prometheus-7b-v2.0`, 4-bit NF4 |
| Karşılaştırmalı hakem seçeneği | GPT-4o kodda desteklenir; bu rapordaki sonuçlar GPT-4o'ya ait değildir |

Çalışan yerel ortamda CUDA destekli PyTorch ve ilgili `transformers`, `peft`, `bitsandbytes` ve Jupyter bileşenleri kullanılmıştır. Bu donanıma sığabilmek için hedef model 4-bit QLoRA ile, yerel hakem ve ödül modeli de 4-bit olarak yüklenmiştir. Ölçülen PyTorch bellek değerleri `max_memory_allocated` üzerinden GiB cinsindedir; bunlar işletim sistemi veya `nvidia-smi` tarafından bildirilen toplam ayrılmış bellekle aynı olmak zorunda değildir.

Prometheus için yapılan gerçek uzun örnek denemesinde 2.817 giriş tokenı ile yaklaşık **6,64 GiB tepe ayrılmış tensör belleği** gözlendi. Bu tek örnek, her uzunluk ve her eşzamanlı GPU yükü için bellek taşması yaşanmayacağını garanti etmez.

## 5. Veri kaynakları ve ayrımlar

### 5.1. Veri kaynakları

| Kaynak | Kullanım | Yerel kaynak bölümündeki örnek sayısı |
|---|---|---:|
| `yahma/alpaca-cleaned` | Aday SFT havuzu | 51.760 eğitim örneği |
| `HuggingFaceH4/no_robots` | Aday havuzu, doğrulama ve test | 9.500 eğitim, 500 test örneği |
| `HuggingFaceH4/ultrafeedback_binarized` | SFT aday havuzu ve tercih hizalaması | 61.135 `train_sft`, 61.135 `train_prefs` |
| `HuggingFaceH4/mt_bench_prompts` | İkinci test istemi kümesi | 80 istem |

Sayılar bu çalışma ortamında yüklenen yerel bölümlere aittir. Veri yükleme kuralları [`src/utils/data_loader.py`](src/utils/data_loader.py) ve [`configs/config.yaml`](configs/config.yaml) içinde tanımlıdır.

### 5.2. Aday havuzu

Kaynak başına üst sınır 20.000 örnektir. Biçim dönüşümü sırasında boş veya geçersiz çiftlerin çıkarılması sonrasında:

| Kaynak | Aday havuzundaki geçerli çift |
|---|---:|
| Alpaca Cleaned | 20.000 |
| No Robots | 9.500 |
| UltraFeedback | 19.993 |
| **Toplam** | **49.493** |

No Robots'un 500 örnekli test bölümü, kategoriye göre tabakalı biçimde **250 doğrulama** ve **250 ayrık test** örneğine bölünmüştür. GP vekil değerlendirmesi ve SFT doğrulaması aynı 250 örnekli doğrulama kümesini kullanır. İkili hakem karşılaştırmalarındaki No Robots istemleri ise ayrık test bölümünden gelir.

**Metodolojik sınır:** GP fonksiyonu doğrulama kümesine göre seçildiğinden, aynı kümedeki SFT doğrulama kayıpları tamamen bağımsız nihai performans kanıtı değildir. No Robots test ayrımı ayrı tutulsa da kaynaklar arası anlamsal tekrar veya ön eğitim/veri sızıntısı bu raporda kapsamlı biçimde doğrulanmış değildir.

### 5.3. Test kapsamı

- **No Robots:** 250 ayrık test istemi.
- **MT-Bench:** 80 istemin yalnızca ilk turu. Bu uygulama, çok turlu tam MT-Bench protokolü veya resmi MT-Bench puanı değildir.
- Her biri için yanıt üretiminde `greedy` çözümleme ve en fazla 512 yeni token kullanılmıştır.

## 6. Ön işleme ve altı öznitelik

### 6.1. Semantik kümeleme

İstem ve yanıt metinleri birleştirilerek BGE modeliyle 384 boyutlu, L2 normalize edilmiş vektörlere dönüştürülür. `KMeans(n_clusters=20, n_init=10, random_state=42)` çalıştırılır. Her aday için atanmış kümeye ait merkez uzaklığı kosinüs uzaklığıyla hesaplanır.

Gerçek aday küme büyüklükleri **1.576 ile 3.824** arasındadır. Tabakalı seçim, bu eşit olmayan havuz büyüklüklerine rağmen her kümeden 50 örnek alır. Dolayısıyla tabakalı set, kaynak havuzunun küme frekanslarını aynen yansıtmayı değil, kümeler arasında daha eşit temsil sağlamayı hedefler. Küme eşitliği, konu veya demografik kapsayıcılığın eksiksiz olduğu anlamına gelmez.

### 6.2. Öznitelik tanımları

| Öznitelik | Açıklama |
|---|---|
| `L_x` | İstemin kırpma öncesi token uzunluğu |
| `L_y` | Yanıtın kırpma öncesi token uzunluğu |
| `PPL` | Yanıtın isteme koşullu şaşkınlığı: `exp(CE(y | x))` |
| `IFD` | Koşullu ve koşulsuz yanıt kayıpları oranı: `CE(y | x) / CE(y)` |
| `H_y` | İsteme koşullu yanıt konumlarındaki ortalama model tahmin entropisi |
| `D_div` | Yanıtın type-token oranı ile atanmış küme merkezine kosinüs uzaklığının çarpımı |

Kayıp ve entropi hesabında istem ve yanıt başına en fazla 512 token kullanılır. Koşulsuz `CE(y)` için yanıt üzerinde ayrıca ileri yayılım yapılır. Her öznitelik ayrı ayrı **%1–%99 yüzdeliklerinde kırpılır** ve min-maks yöntemiyle `[0, 1]` aralığına ölçeklenir. `L_x` ve `L_y` ham uzunlukları temsil ederken model tabanlı istatistikler kırpılmış içerikte hesaplanır.

Havuzun ham yanıt uzunluğu ortalaması yaklaşık **201,9 token**, medyanı **140 token**dur. Ham `PPL` dağılımı çok çarpıktır; ortalama değer yaklaşık 1.335,6 iken medyan 4,33'tür. Bu nedenle uç değer kırpması ve ham/normalize değerlerin ayrımına dikkat edilmelidir. Kaynak: [`outputs/tables/01_feature_summary.csv`](outputs/tables/01_feature_summary.csv), [`src/preprocessing/feature_extraction.py`](src/preprocessing/feature_extraction.py).

## 7. Genetik programlama

### 7.1. Gösterim ve arama

Bir GP bireyi, altı normalize öznitelik üzerinde çalışan bir ifade ağacıdır. İşleçler arasında toplama, çıkarma, çarpma, analitik bölüm, korumalı logaritma, mutlak değerin karekökü, minimum ve maksimum bulunur. Analitik bölüm:

```text
aq(a, b) = a / sqrt(1 + b²)
```

Bu tanım, paydanın sıfıra yaklaşması durumunda klasik bölmenin yol açtığı süreksizlikten kaçınır. Ayarlanan popülasyon 24, nesil sayısı 10, azami ağaç derinliği 6 ve elit sayısı 2'dir. Alt ağaç çaprazlaması, nokta mutasyonu ve anlam odaklı hoist mutasyonu kullanılır.

### 7.2. Vekil değerlendirme

Her aday ağaç örnekleri puanlar; 20 kümenin her birinden en yüksek skorlu 50 örnek seçilir. Seçilen 1.000 örnek 0,5B vekil modelin LoRA adaptörünü kısa süreli eğitmek için kullanılır:

1. **Aşama A:** 20 eğitim adımı ve 50 örnekli doğrulama alt kümesi.
2. **Aşama B:** Aşama A'daki adayların yaklaşık en iyi yarısı için adaptör sıfırdan yeniden başlatılır; 60 adım eğitilir ve 250 örnekli doğrulama kümesindeki kategori kayıpları hesaplanır.
3. Elenen bireylere terfi eden adayların kategori bazında en kötü kayıp vektörü atanır.

LoRA başlangıcı ve veri sırası sabit tohumla belirlenir. Ebeveynler kategori kayıplarında MAD toleranslı çift aşamalı ε-lexicase ile seçilir; eşitlik halinde küçük ağaç tercih edilir. Birebir ve yaklaşık aynı veri seçimi üreten adaylar hash/Jaccard önbelleğinden yararlanabilir; Jaccard eşiği 0,95'tir. Yaklaşık önbellekleme hesaplamayı azaltır, ancak benzer veri kümelerinin aynı uygunlukla temsil edilmesi bir yaklaşımdır.

### 7.3. Pareto sonucu

Nihai seçim, ortalama kategori kaybı ve ağaç boyutundaki Pareto cephesinin diz noktasıdır:

| İfade | Vekil ortalama kategori kaybı | Ağaç boyutu |
|---|---:|---:|
| `mul(sqrt_abs(sqrt_abs(PPL)), protected_log(H_y))` | 1,906613 | 6 |
| **`aq(H_y, IFD)` — seçilen** | **1,906714** | **3** |
| `H_y` | 1,919294 | 1 |

En küçük vekil kayıp 6 düğümlü ifadeye aittir; seçilen 3 düğümlü ifade ise çok yakın kayıp ve daha düşük karmaşıklık arasındaki dengeyi temsil eder. Seçilen fonksiyon:

```text
f_GP*(x) = H_y / sqrt(1 + IFD²)
```

Buradaki `H_y` ve `IFD`, GP'ye verilen **normalize edilmiş** özniteliklerdir. Bu formülün seçilmiş olması tek başına `H_y` veya `IFD` için evrensel bir nedensel ilişki kanıtlamaz. Kaynaklar: [`gp_pareto_front.csv`](outputs/tables/gp_pareto_front.csv), [`gp_evolution_history.csv`](outputs/tables/gp_evolution_history.csv).

## 8. Dört SFT veri seçimi

| Varyant | Seçim yöntemi |
|---|---|
| Rand1k | Aday havuzundan sabit tohumla tekrarsız rastgele 1.000 örnek |
| IFD1k | Ham IFD değeri en yüksek 1.000 örnek |
| GP-Top1k | GP skoruna göre havuz genelinde en yüksek 1.000 örnek |
| GP-Strat1k | Aynı GP skoruyla 20 kümenin her birinden 50 örnek |

Seçilen kümelerin özellikleri:

| Varyant | Alpaca | No Robots | UltraFeedback | Ortalama ham istem tokenı | Ortalama ham yanıt tokenı |
|---|---:|---:|---:|---:|---:|
| Rand1k | 378 | 213 | 409 | 93,9 | 194,2 |
| IFD1k | 35 | 703 | 262 | 155,1 | 334,0 |
| GP-Top1k | 274 | 211 | 515 | 146,0 | 17,7 |
| GP-Strat1k | 339 | 303 | 358 | 156,0 | 48,1 |

Bu uzunluklar, işlenmiş **ham öznitelik tablosundan** seçilmiş örnekler için hesaplanmıştır; hedef modelde kırpma ve kullanılan tokenizer nedeniyle SFT sırasında işlenen token sayısıyla doğrudan aynı değildir. Seçim yöntemleri aynı sayıda örnek kullansa da aynı sayıda yanıt tokenı veya aynı kaynak dağılımını kullanmamıştır.

GP-Top1k ve GP-Strat1k arasında **448 ortak örnek** vardır. Bu nedenle iki koşul bağımsız veri kümeleri gibi yorumlanmamalıdır. Özellikle GP-Top1k ve GP-Strat1k'nın kısa eğitim yanıtları, aşağıdaki üretilen yanıt uzunluklarıyla birlikte incelenmelidir.

## 9. SFT eğitimi ve sonuçları

### 9.1. Eğitim düzeni

Hedef model `Qwen/Qwen2.5-3B`, 4-bit QLoRA ve **29.933.568 eğitilebilir parametre** ile eğitildi. Dört model için ortak ayarlar: 3 epoch, etkili batch 16, mikro-batch 2, öğrenme oranı `2 × 10⁻⁴`, azami dizi uzunluğu 768 ve 189 optimizer adımıdır. Kayıp yanıt tokenlarında hesaplanır. Eğitim döngüsü TRL yerine proje içi PyTorch/PEFT uygulamasıdır.

### 9.2. Kaydedilen metrikler

| Model | Başlangıç doğrulama kaybı | En iyi doğrulama kaybı | Son doğrulama kaybı | Süre (dk) | Tepe VRAM (GiB) |
|---|---:|---:|---:|---:|---:|
| Rand1k | 2,043 | 2,003 | 2,087 | 110,8 | 6,036 |
| IFD1k | 2,043 | **1,997** | **2,048** | 114,7 | 6,036 |
| GP-Top1k | 2,043 | 2,011 | 2,100 | 80,8 | 5,585 |
| GP-Strat1k | 2,043 | 2,003 | 2,091 | 71,4 | 6,028 |

Kaynak: [`outputs/tables/sft_runs.csv`](outputs/tables/sft_runs.csv).

- Bu doğrulama ölçümünde en düşük kaydedilen ve son kayıp IFD1k'dadır.
- Dört koşulda son doğrulama kaybı, o koşulun önceki en iyi doğrulama kaybından yüksektir. Bu, daha fazla eğitimle genellemenin bozulabileceğine işaret eder; ancak tek başına kapsamlı aşırı öğrenme kanıtı değildir.
- Kod eğitim sonunda **son adaptörü** kaydeder. Tablodaki “en iyi doğrulama kaybı” ayrı bir en iyi-adım adaptörünün kaydedildiği anlamına gelmez.
- Farklı yanıt uzunlukları ve işlenen token hacimleri nedeniyle eğitim süreleri yalnızca seçim algoritmalarının maliyeti olarak yorumlanmamalıdır.

## 10. Tercih hizalaması: DPO ve R-DPO

### 10.1. Yöntem ve bütçe

IFD1k ve GP-Strat1k SFT adaptörleri başlangıç politikalarıdır. Her biri için DPO ve R-DPO çalıştırılmıştır. Referans, aynı SFT adaptörünün dondurulmuş kopyasıdır. UltraFeedback tercih havuzundan 10.000 çift yüklenir; her koşu 150 adım ve etkili batch 16 ile sınırlandığından, bu koşuda yaklaşık **2.400 çiftlik adım bütçesi** kullanılır. `n_train=10000`, 10.000 çiftin tamamının işlendiği anlamına gelmez.

Standart DPO'da tercih edilen ve reddedilen yanıtların politika/referans log-olasılıkları arasındaki fark kullanılır. Bu uygulamadaki R-DPO, sigmoid girdisine ayrıca `−α(|y_w| − |y_l|)` ekler; `β=0,1`, R-DPO için `α=0,05`tir. Bu özel uygulama biçimi [`src/training/dpo_trainer.py`](src/training/dpo_trainer.py) içindedir.

### 10.2. Sonuçlar

| Model | Yöntem | Adım | Son kayıp | Son ödül doğruluğu | Süre (dk) | Tepe VRAM (GiB) |
|---|---|---:|---:|---:|---:|---:|
| IFD-DPO | DPO | 150 | 0,642 | 0,650 | 174,4 | 5,634 |
| IFD-RDPO | R-DPO | 150 | 3,239 | 0,609 | 168,1 | 5,634 |
| GP-DPO | DPO | 150 | 0,644 | 0,653 | 172,0 | 5,634 |
| GP-RDPO | R-DPO | 150 | 3,178 | 0,563 | 170,7 | 5,634 |

Kayıp ve ödül doğruluğu **son 20 eğitim adımının ortalamasıdır**; bağımsız bir tercih testindeki doğruluk değildir. “Ödül doğruluğu”, kodda uzunluk cezası eklenmemiş politika/referans marjının pozitif olmasıyla ölçülür. DPO ile R-DPO kayıpları farklı amaç terimleri içerdiğinden sayısal büyüklüklerini doğrudan kalite sıralaması olarak karşılaştırmak doğru değildir.

Kaynak: [`outputs/tables/04_alignment_runs.csv`](outputs/tables/04_alignment_runs.csv).

## 11. GRPO hizalaması

Her adımda iki istem ve istem başına dört örneklemeli yanıt kullanılır. Dondurulmuş 4-bit GRM ödül modeli her yanıtı puanlar; ödüller grup içinde ortalama ve standart sapma ile normalize edilerek avantaj elde edilir. Uygulama tek kullanımlık, on-policy bir güncelleme ve SFT referansına karşı `β=0,04` ağırlıklı k3 KL cezası kullanır. TRL'nin tüm GRPO seçenekleriyle eşdeğer olduğu varsayılmamalıdır.

| Model | Adım | Kullanılan istem | Başlangıç ödülü | Son ödül | Son k3 KL | Süre (dk) | Tepe VRAM (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| IFD-GRPO | 200 | 400 | −7,250 | −7,247 | 0,00698 | 101,2 | 6,942 |
| GP-GRPO | 200 | 400 | −5,256 | −6,016 | 0,00511 | 90,2 | 6,943 |

Başlangıç ve son ödüller sırasıyla ilk ve son 10 adımın ortalamasıdır; farklı istemlerden üretimler içerir. Bunlar karşılaştırmalı bağımsız test puanları değildir ve tek başına ödül modeline göre genelleşen iyileşme göstermez. Eğitim sırasındaki k3 tahmini ile aşağıdaki tam-sözlük token KL hesabı aynı istatistik değildir.

## 12. Yanıt üretimi, uzunluk ve KL

On modelin her biri için 330 yanıt üretilmiştir: toplam **3.300 model-istem yanıtı**. JSONL çıktıları [`outputs/tables/generations/`](outputs/tables/generations/) altında, özetler [`generation_stats.csv`](outputs/tables/generation_stats.csv) içindedir.

| Model | No Robots ort. token | No Robots EOS ile bitiş | MT-Bench ort. token | MT-Bench EOS ile bitiş | No Robots KL |
|---|---:|---:|---:|---:|---:|
| SFT-Rand1k | 194,4 | %93,2 | 230,7 | %93,8 | — |
| SFT-IFD1k | 256,5 | %77,6 | 226,8 | %90,0 | — |
| SFT-GP-Top1k | 151,6 | %90,4 | 133,6 | %97,5 | — |
| SFT-GP-Strat1k | 160,1 | %87,2 | 117,3 | %98,8 | — |
| IFD-GRPO | 267,2 | %79,2 | 259,6 | %90,0 | 0,00209 |
| IFD-DPO | 283,8 | %73,2 | 269,4 | %87,5 | 0,00176 |
| IFD-RDPO | 297,2 | %69,6 | 301,5 | %80,0 | 0,00455 |
| GP-GRPO | 165,9 | %88,4 | 135,0 | %98,8 | 0,00252 |
| GP-DPO | 161,9 | %90,8 | 133,0 | %96,3 | 0,00140 |
| GP-RDPO | 192,2 | %84,4 | 166,8 | %96,3 | 0,00451 |

KL, hizalanmış politikanın kendi SFT omurgasına göre dağılımsal `KL(policy || SFT)` değeridir; üretilen token geçmişleri üzerinde tüm sözlük için hesaplanır. No Robots'ta ilk 100, MT-Bench'te mevcut 80 isteme kadar kullanılır. SFT satırlarında kendi kendisine karşı KL raporlanmaz. Gösterilen küçük KL değerleri tek başına yanıt kalitesini veya küçük bir kalite farkını garanti etmez.

**Kırpılma uyarısı:** “EOS ile bitiş” 512 token üst sınırına ulaşmadan biten yanıtların oranıdır. Örneğin IFD-RDPO'nun No Robots yanıtlarının yaklaşık %30,4'ü bu ölçüte göre sınır içinde tamamlanmamıştır. Uzunluk ve hakem karşılaştırmaları, kesilmiş yanıtların olası etkisi dikkate alınarak yorumlanmalıdır.

**Süre ölçümü uyarısı:** `Model_IFD-GRPO / no_robots` için tabloda görülen 0,01 saniye, kesintiden sonra mevcut yanıtlar yeniden kullanılırken kaydedilmiştir; 250 yanıtın gerçek üretim süresi değildir. Diğer süreler de yükleme/KL dahil kapsam ve resume davranışına göre değerlendirilmelidir; tüm satırlar temiz bir uçtan uca kıyaslama oluşturmaz.

## 13. İkili hakem protokolü

### 13.1. Uygulama

[`src/evaluation/llm_judge.py`](src/evaluation/llm_judge.py), Prometheus-2'nin relative grading şablonunu kullanır. Veri akışında altın referans yanıtı sağlanmadığından, şablonun referans alanında referansın bulunmadığı belirtilir; hakem istem ve kalite rubriğine dayanır.

Bir istem ve iki yanıt için:

1. Yanıtlar `(A, B)` olarak değerlendirilir.
2. İkinci kez `(B, A)` sırasıyla değerlendirilir.
3. A her iki sıralamada da tercih edilmişse puan 1; her ikisinde de kaybetmişse 0; aksi durumda 0,5'tir.
4. Kararlar sıralı istem/yanıt içeriğinden türetilen anahtarla JSONL önbelleğine yazılır.

Bu yaklaşım sıra etkisini görünür kılar, ancak hakem yanlılığını ortadan kaldırdığını kanıtlamaz. Her karşılaştırma için **ham win-rate**, puanların 100 ile çarpılmış ortalamasıdır. `split_rate`, puanı 0,5 olan örneklerin oranıdır; yalnızca hakemin gerçek bir beraberlik kararı değildir.

**LC Win-Rate**, skorların `tanh(uzunluk farkı / uzunluk farkı standart sapması)` üzerine lojistik regresyonundan sıfır uzunluk farkındaki tahmindir. Uygulama AlpacaEval tarzından esinlenmiş basitleştirilmiş bir düzeltmedir; resmi AlpacaEval LC metriğiyle birebir aynı olduğu iddia edilmemelidir. Farklı yanıt uzunluklarını istatistiksel olarak hesaba katsa da içerik, üslup ve kesilme etkilerini ayırmaz.

### 13.2. Kapsam ve kalite kontrolü

- **8 model çifti × 330 istem = 2.640 karşılaştırma satırı.**
- Her satırda iki sıralama vardır: toplam **5.280 sıralı karar kullanımı**.
- Aynı sıralı istem/yanıt içeriğinin yeniden kullanılmasıyla **4.600 benzersiz karar** önbellekte bulunur; bu sayı fiilen yapılan API/model çağrısı sayısını tek başına kanıtlamaz.
- Yerel Prometheus'ta geçerli `[RESULT] A/B` bulunmadığında kod uyarı verip sonucu `C` olarak beraberlik puanına dönüştürür. Önbellekte **17 benzersiz `C`**, sonuç tablosunda tekrar kullanım dahil **35 sıralı `C` kullanımı** ve en az bir `C` içeren **23 karşılaştırma satırı** vardır.
- Tüm 2.640 satırın **867'si (%32,8)** 0,5 puan almıştır. Bu oran pozisyon ayrışmasını, aynı/benzer yanıtları ve geçersiz kararları birlikte içerebilir.
- Model başına 80 MT-Bench istemi ve 250 No Robots istemi, görev çeşitliliği ve bağımsızlık varsayımları bakımından sınırlıdır.

Kaynaklar: [`judge_results.csv`](outputs/tables/judge_results.csv), [`judge_per_prompt.csv`](outputs/tables/judge_per_prompt.csv), [`judge_cache_prometheus_54d54297c8b8.jsonl`](outputs/tables/judge_cache_prometheus_54d54297c8b8.jsonl).

## 14. Sekiz kritik karşılaştırmanın sonuçları

Her satırda ilk model A, ikinci model B'dir. Değerler A'nın B'ye karşı puanıdır; **%50** dengeli skora karşılık gelir. `Split`, 0,5 puanlı istem oranıdır. Güven aralıkları yalnızca ham puan içindir.

| Karşılaştırma: A / B | İstem kümesi | n | Ham % | LC % | Split % | Ham %95 bootstrap aralığı |
|---|---|---:|---:|---:|---:|---:|
| SFT-GP-Strat1k / SFT-Rand1k | No Robots | 250 | 28,60 | 28,75 | 25,20 | 24,00–33,20 |
| SFT-GP-Strat1k / SFT-Rand1k | MT-Bench | 80 | 28,13 | 39,39 | 33,75 | 20,62–35,62 |
| SFT-GP-Strat1k / SFT-IFD1k | No Robots | 250 | 51,20 | 47,08 | 28,00 | 45,80–56,40 |
| SFT-GP-Strat1k / SFT-IFD1k | MT-Bench | 80 | 41,88 | 45,82 | 33,75 | 33,12–50,62 |
| SFT-GP-Strat1k / SFT-GP-Top1k | No Robots | 250 | 44,60 | 44,81 | 26,00 | 39,20–50,00 |
| SFT-GP-Strat1k / SFT-GP-Top1k | MT-Bench | 80 | 40,00 | 41,47 | 45,00 | 32,50–48,12 |
| GP-GRPO / IFD-GRPO | No Robots | 250 | 48,20 | 42,64 | 25,20 | 42,80–53,60 |
| GP-GRPO / IFD-GRPO | MT-Bench | 80 | 38,75 | 55,60 | 37,50 | 30,63–47,50 |
| GP-DPO / IFD-DPO | No Robots | 250 | 50,00 | 43,19 | 20,80 | 44,40–55,60 |
| GP-DPO / IFD-DPO | MT-Bench | 80 | 33,13 | 44,38 | 33,75 | 25,00–41,88 |
| GP-RDPO / IFD-RDPO | No Robots | 250 | 42,40 | 37,99 | 28,80 | 37,20–47,60 |
| GP-RDPO / IFD-RDPO | MT-Bench | 80 | 33,13 | 44,47 | 26,25 | 25,00–41,88 |
| GP-RDPO / GP-DPO | No Robots | 250 | 49,60 | 51,89 | 49,60 | 45,20–54,00 |
| GP-RDPO / GP-DPO | MT-Bench | 80 | 55,00 | 48,98 | 52,50 | 47,50–62,50 |
| GP-GRPO / GP-RDPO | No Robots | 250 | 50,60 | 47,43 | 42,00 | 45,80–55,20 |
| GP-GRPO / GP-RDPO | MT-Bench | 80 | 45,63 | 52,95 | 53,75 | 38,12–53,12 |

**Bootstrap yöntemi:** Bu rapor için [`judge_per_prompt.csv`](outputs/tables/judge_per_prompt.csv) içindeki istem başına `score_a` değerleri her çift ve istem kümesinde ayrı ayrı, aynı büyüklükte yerine koyarak 10.000 kez örneklendi; tohum 42, aralıklar %2,5 ve %97,5 yüzdelikleridir. Tablo 0/0,5/1 puan ortalamasının örnekleme belirsizliğini özetler; LC Win-Rate için güven aralığı değildir. İstemlerin bağımsız ve benzer dağılımdan geldiği varsayımına, tek hakeme, aynı modellerin birden çok çiftte kullanılmasına ve çoklu karşılaştırmalara ilişkin sınırlamalar geçerlidir.

### 14.1. SFT veri seçimi

- **GP-Strat1k / Rand1k:** Ham puan No Robots'ta %28,60, MT-Bench'te %28,13'tür. Bu deneyde hakem, rastgele seçilmiş modelin yanıtlarını daha sık tercih etmiştir. LC düzeltmesi özellikle MT-Bench sonucunu %39,39'a çıkarır; buna rağmen %50'nin altındadır. LC için bu tabloda belirsizlik aralığı hesaplanmamıştır.
- **GP-Strat1k / IFD1k:** No Robots ham puanı %51,20 ve ham bootstrap aralığı %45,80–%56,40'tır; dengeli skorla uyumludur. LC tahmini %47,08'dir. MT-Bench ham puanı %41,88'dir. Bu sonuçlar istikrarlı bir GP üstünlüğünü göstermemektedir.
- **GP-Strat1k / GP-Top1k:** Her iki kümede ham ve LC değerleri %50'nin altındadır. No Robots ham aralığı üst uçta %50'ye ulaşır; MT-Bench'te örnek sayısı daha küçüktür. Yalnızca bu tek koşudan tabakalandırmanın genel olarak zararlı olduğu sonucuna gidilemez.

### 14.2. Hizalama

- **GP / IFD omurgaları:** GRPO ve DPO'nun No Robots ham puanları yaklaşık dengelidir; MT-Bench ham puanları GP lehine değildir. GP-GRPO / IFD-GRPO için MT-Bench ham değeri %38,75 iken LC tahmini %55,60'tır. Bu yön değişimi, uzunluk düzeltmesi varsayımlarının incelenmesini özellikle önemli kılar.
- **R-DPO / DPO:** GP-RDPO / GP-DPO puanı No Robots'ta %49,60, MT-Bench'te %55,00'dır; iki kümede de 0,5 puan oranı yaklaşık %50'dir. Birebir aynı üretilmiş yanıt sayısı sırasıyla **56/250** ve **28/80**'dir; yüksek split oranının bir kısmını aynı yanıtlar açıklayabilir.
- **GRPO / R-DPO:** GP omurgasında ham puan No Robots'ta %50,60, MT-Bench'te %45,63'tür; aralıklar geniştir ve her iki kümede de yüksek split oranı vardır.

Bu karşılaştırmalar arasında tek bir hakeme, tek tohuma ve farklı örnek uzunluklarına dayalı sonuçlarla yöntemlerin evrensel sıralaması kurulamaz.

## 15. Çıktılar ve çalışma durumu

| Aşama | Durum | Başlıca dosyalar |
|---|---|---|
| Ortam ve veri | Tamamlandı | [`notebooks/00_environment_check.ipynb`](notebooks/00_environment_check.ipynb) |
| Ön işleme | Tamamlandı | `data/processed/features_raw.parquet`, `features_normalized.parquet`, `clustering.npz` |
| GP | Tamamlandı | `data/processed/f_gp_star.json`, `d_gp_1k.parquet`, `d_gp_top1k.parquet`; [`gp_pareto_front.csv`](outputs/tables/gp_pareto_front.csv) |
| Dört SFT | Tamamlandı | [`sft_runs.csv`](outputs/tables/sft_runs.csv), yerel SFT adaptörleri |
| Dört DPO/R-DPO ve iki GRPO | Tamamlandı | [`04_alignment_runs.csv`](outputs/tables/04_alignment_runs.csv), yerel hizalama adaptörleri |
| Yanıt ve token metrikleri | Tamamlandı | [`generation_stats.csv`](outputs/tables/generation_stats.csv), [`generations/`](outputs/tables/generations/) |
| Yerel ikili hakem | Tamamlandı | [`judge_results.csv`](outputs/tables/judge_results.csv), [`judge_per_prompt.csv`](outputs/tables/judge_per_prompt.csv) |
| Birleşik tablo ve grafikler | Tamamlandı | [`05_final_results.csv`](outputs/tables/05_final_results.csv), [`outputs/figures/`](outputs/figures/) |
| İnsan veya GPT-4o hakemi | Bu koşuda yapılmadı | Kodda GPT-4o seçeneği vardır; sonuçlar yerel Prometheus'a aittir |
| Çoklu tohum ve bağımsız tekrar | Henüz yapılmadı | Önerilen sonraki çalışma |

`Datasets/`, `data/processed/` içeriği ve `outputs/checkpoints/` ağırlıkları `.gitignore` kapsamındadır. Bu nedenle Git'teki tablolar ve notebook çıktıları, tek başlarına model adaptörlerini veya ham verileri başka bir makineye taşımaz. Yerel checkpoint'ler ve uygun veri/model önbellekleri ayrıca saklanmalıdır.

## 16. Kritik sınırlamalar ve dikkat edilmesi gerekenler

1. **Tek tohum ve tek koşu:** 42 tohumu dışında çoklu tohum tekrarı yoktur. Verilen bootstrap aralıkları model eğitimi, GP araması veya hakem belirsizliğinin tümünü kapsamaz.
2. **Full SFT veya temel model kıyası yok:** 1.000 örnekli dört model karşılaştırılır; tüm havuzla eğitim ve sıfır-adaptör taban model performansı bu sonuçlardan çıkarılamaz.
3. **Doğrulamanın yeniden kullanımı:** GP seçimi ve hedef SFT doğrulaması aynı No Robots doğrulama örneklerine dayanır. Nihai yorumda ayrık test bulguları ön planda tutulmalıdır.
4. **Örnek sayısı eşit, token ve kaynak bütçesi eşit değil:** Özellikle GP-Top1k'nın ortalama ham eğitim yanıtı 17,7 token, IFD1k'nınki 334,0 tokendır. Kaynak dağılımları da belirgin farklıdır.
5. **Üretim sınırı ve uzunluk:** En fazla 512 token üretimi ve farklı EOS bitiş oranları, kalite ve uzunluk karşılaştırmalarını etkileyebilir.
6. **Hakem güvenilirliği:** Tek otomatik hakem, örneklenmiş çıktı değil greedy karar, referans yanıtının yokluğu, sıralama etkileri ve geçersiz `C` kararları dikkate alınmalıdır. 768 token sınırının tüm istemlerde geçerli karar garantisi yoktur.
7. **LC istatistiğinin sınırı:** Projedeki lojistik düzeltme basitleştirilmiştir; resmi bir benchmark skoruyla karıştırılmamalı ve nedensel uzunluk düzeltmesi olarak sunulmamalıdır.
8. **Yanıtlar ve karşılaştırmalar bağımsız değil:** Aynı istemler ve modeller birden fazla çiftte yer alır; ayrıca kimi model yanıtları birebir aynıdır.
9. **Vekil ve hedef model farklıdır:** GP'nin 0,5B doğrulama kaybındaki başarısı 3B modelde veya hakem değerlendirmesinde otomatik olarak daha iyi kaliteye dönüşmek zorunda değildir.
10. **Kaynak süreleri karşılaştırılabilirliği:** `generation_stats.csv` içindeki IFD-GRPO/No Robots süresi resume nedeniyle eksiktir. GPU çalışma koşulları ve token sayıları da farklıdır.
11. **SFT doğrulama eğrisi grafiği:** SFT geçmişi doğrulama kayıtlarını `type=\"eval\"` olarak tutarken `plot_loss_curves` doğrulama için `type=\"val\"` arar. Bu nedenle mevcut SFT kayıp grafiğindeki doğrulama eğrileri güvenilir biçimde gösterilmeyebilir; sayısal doğrulama sonuçları özet tablodan okunmalıdır.
12. **Lisans ve veri yönetimi:** Kaynak veri kümelerinin ve modellerin lisansları ile kullanım koşulları, paylaşım veya tez yayını öncesinde ayrıca doğrulanmalıdır.

## 17. Önerilen sonraki çalışmalar

### Öncelik 1 — Bulguların güvenilirliği

- Hakem çıktılarındaki 17 benzersiz geçersiz kararı ve yüksek split oranlı örnekleri gözden geçirmek; gerekirse geçersiz kararları ayrı bir durum olarak yeniden değerlendirmek.
- Aynı örnekler üzerinde kör insan değerlendirmesi veya bağımsız ikinci bir hakemle uzlaşmayı ölçmek. GPT-4o kullanılırsa API maliyetini ve veri gönderimini önceden değerlendirmek.
- LC Win-Rate için yeniden örneklemeli belirsizlik aralıkları, çiftler arası bağımlılık ve çoklu karşılaştırma düzeltmesi içeren bir analiz hazırlamak.
- EOS ile tamamlanmayan yanıtları ayrıca analiz etmek ve sınır değişikliklerinin sonuçları etkileyip etkilemediğini sınamak.

### Öncelik 2 — Deney tasarımı

- Rastgele seçim, GP ve eğitim için farklı tohumlarla bağımsız tekrarlar yapmak; ortalama ve tohumlar arası değişimi raporlamak.
- Eşit örnek sayısı yanında **eşit yanıt-token bütçeli** ve mümkünse kaynak/uzunluk dağılımı eşleştirilmiş karşılaştırmalar yürütmek.
- Doğrulama kaybına göre erken durdurma ve en iyi adaptör kaydı gibi seçenekleri ayrı deney olarak sınamak; mevcut son-adım sonuçlarıyla karıştırmamak.
- Ayrık yeni görevler, insan tercih verileri ve uygun olduğu durumlarda tam çok turlu değerlendirme eklemek.
- GP'nin seçtiği kısa yanıtlara neden ağırlık verdiğini, öznitelik dağılımlarını ve küme başına seçimleri incelemek.

### Öncelik 3 — Mühendislik ve yeniden üretilebilirlik

- SFT doğrulama grafiğindeki `eval`/`val` etiket uyuşmazlığını gidermek.
- Resume sonrası üretim süresini birikimli ve işlem kapsamı açık olacak biçimde kaydetmek.
- Veri ve model sürümlerini, bağımlılıkları, checkpoint hash'lerini ve çalıştırma ortamını sabitlemek; Git dışında kalan veriler ile adaptörleri güvenli biçimde arşivlemek.
- Raporlanan en önemli sonuçları yeniden hesaplayan, giriş dosyalarını ve istatistiksel yöntemi açıkça belirten bir analiz iş akışı oluşturmak.

## 18. Genel sonuç

Proje, sınırlı GPU belleğinde veri hazırlamadan GP tabanlı seçime, dört SFT varyantına, altı hizalama koşusuna ve yerel ikili hakem değerlendirmesine uzanan çalışır bir araştırma hattı ortaya koymuştur. Seçilen GP fonksiyonu yorumlanabilir ve basittir; ancak bu deneyde basitlik, bağımsız testlerde diğer tüm seçimlere karşı kalite üstünlüğüne dönüşmemiştir.

Özellikle GP-Strat1k'nın Rand1k karşısındaki düşük ham hakem puanı ve yöntemler arasındaki büyük yanıt uzunluğu farkları, projenin en önemli ampirik bulgularıdır. Bu sonuçlar başarısızlık olarak gizlenmemeli; veri seçimi, token bütçesi ve değerlendirme yanlılığının birlikte incelenmesi için araştırma sorusu olarak kullanılmalıdır.
