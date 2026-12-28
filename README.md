# BİL405: Oyun Verisiyle Oyuncu Davranışı Analizi

## Klasörler
- `game/` Phaser 3 oyunu (statik site)
- `supabase/events.sql` olay tablosu

## Yerelde çalıştırma
```
python -m http.server 8000 --directory game
```
Ardından http://localhost:8000 . Adrese `?debug` eklenirse "CSV indir" düğmesi çıkar.

## Veritabanını bağlama
1. `supabase/events.sql` dosyasını Supabase SQL Editor'da çalıştır.
2. `game/js/config.js` içine proje URL'sini ve **anon** anahtarını yaz.

## Turlar (`config.js`)
| Aşama | GAME_VERSION | ROUND |
|---|---|---|
| Pilot | `pilot` | 1 |
| 1. tur | `tur1` | 1 |
| 2. tur (A/B) | `tur2` | 2 |

1. tur başladıktan sonra oyun değiştirilmez. 2. turda dinamik zorluk, model eklendikten
sonra çalışır; şu an yalnızca A/B grubu atanır. 2. turda 1. turda oynamamış kişiler oynamalı.

## Ön işleme (`ml/on_isleme.py`)
```
pip install -r requirements.txt
python ml/on_isleme.py data/events_rows.csv
```
`data/haric_oyuncular.txt` içindeki oyuncular (tasarımcının kendi test oyunları) otomatik çıkarılır;
geçici olarak başka birini çıkarmak için `--haric <player_id>` eklenebilir.
Varsayılan olarak yalnızca `game_version = 'tur1'` satırlarını alır, çift `event_id`'leri atar.
Çıktılar `data/attempts.csv` ve `data/players.csv`.

### `attempts.csv` (her deneme bir satır)
Modelde yalnızca `model_row == True` satırları kullanılır (başlangıcı kayıtlı ve ölüm ya da
bölüm sonuyla biten denemeler). Yarım denemeler çıkarılır: oyundaki model kararını deneme bitince
verir; ayrıca "ölmedi ve bitirmedi" bilgisi etiketi doğrudan ele verirdi.

| Sütun | Anlamı |
|---|---|
| `quit` | **Sınıflandırma hedefi.** Oturumun son biten denemesi ve o oturumda oyun bitmemiş → 1 |
| `completion_time` | **Regresyon hedefi.** Başarılı denemenin süresi (sn); diğerlerinde boş |
| `level` | Bölüm (1–7) |
| `attempt_no` | Oyuncunun kaçıncı denemesi |
| `attempt_in_level` | O bölümde kaçıncı deneme |
| `duration_s` | Deneme süresi (sn) |
| `died` | Deneme ölümle bitti mi (0/1) |
| `jumps`, `jumps_per_s` | Zıplama sayısı ve saniyedeki zıplama |
| `powerups` | Toplanan kalkan |
| `mean_reaction_ms` | Ortalama tepki süresi; yakında engel yoksa **boş** (imputer gerekir) |
| `prev_outcome` | Önceki denemenin sonucu: `yok`, `death`, `complete` (nominal) |
| `consecutive_deaths` | Bu deneme dahil üst üste ölüm sayısı |
| `deaths_in_level_so_far` | Bu bölümde şimdiye kadarki ölüm |
| `deaths_so_far`, `levels_completed_so_far` | Oyuncunun şimdiye kadarki toplamları |
| `play_time_so_far_s` | Şimdiye kadarki toplam oynama süresi |
| `experience` | `hic` < `biraz` < `cok` (ordinal → OrdinalEncoder) |
| `device` | `klavye`, `dokunmatik` (nominal → OneHotEncoder) |
| `player_id` | **Öznitelik değil:** GroupShuffleSplit / GroupKFold için grup |
| `death_x` | Ölüm konumu (ölüm kümeleme için; churn modelinde kullanılmaz) |

Kimlikler ve zaman damgaları (`attempt_id`, `session_id`, `start_ts`, `end_ts`), `outcome`,
`session_completed_game`, `difficulty`, `ab_group` model özniteliği değildir; `outcome` ve
`session_completed_game` etiketi ele verir.

Tüm "şimdiye kadar" öznitelikleri denemenin sonuna kadarki bilgiyi kullanır; oturumun toplam süresi
gibi geleceği içeren bilgi yoktur.

### `players.csv` (her oyuncu bir satır, kümeleme için)
`sessions`, `attempts`, `deaths`, `death_rate`, `levels_completed`, `max_level`,
`mean_attempts_per_level`, `mean_completion_s`, `mean_speed_px_s` (bölüm genişliği / tamamlama süresi),
`mean_reaction_ms`, `jumps_per_s`, `total_play_s`, `quit_sessions`, `finished_game`, `experience`, `device`.

## Zeynep'in modelleri (`ml/zeynep_modeller.py`)
```
python ml/zeynep_modeller.py                      # üçü birden
python ml/zeynep_modeller.py --sadece kumeleme    # siniflandirma | regresyon | kumeleme
```
Çıktılar `sonuclar/zeynep/` içine yazılır.

| Kısım | Modeller | Çıktılar |
|---|---|---|
| A. Sınıflandırma (`quit`) | Lojistik regresyon (C), KNN ölçekli ve ölçeksiz (k, weights); GridSearchCV + GroupKFold; ROC-AUC ile seçim | `izgara_*.csv` (seçim tablosu), `siniflandirma_test.csv`, `siniflandirma_cv_tum_veri.csv`, `karmasiklik_matrisleri.png`, `roc_egrileri.png`, `knn_olcekleme.png`, `lojistik_katsayilar.csv` |
| B. Regresyon (`completion_time`) | Doğrusal regresyon | `regresyon_dogrusal.csv` (MSE, RMSE, R²), `regresyon_tahmin_gercek.png`, `regresyon_katsayilar.csv` |
| C. Kümeleme (oyuncu tipleri) | K-Means (k-means++); k dirsek + silüetle | `kume_k_secimi.csv`, `kume_dirsek_siluet.png`, `kume_profilleri.csv`, `oyuncu_kumeleri.csv` |

Ortak kurallar (Nur'un modelleriyle karşılaştırılabilmesi için aynısı kullanılmalı):
- Bölme: `GroupShuffleSplit(test_size=0.2, random_state=42)`, grup `player_id`.
- CV: `GroupKFold(n_splits=min(5, oyuncu sayısı))`.
- "Taban (hep 0)" modeli accuracy'nin neden yanıltıcı olduğunu gösterir.
- Regresyonda süreden türeyen öznitelikler (`duration_s`, `jumps_per_s`, `play_time_so_far_s`) hedefi
  ele verdiği için kullanılmaz; yerine denemeden önceki toplamlar (`prior_play_time_s`,
  `prior_levels_completed`) kullanılır.

## Modeli oyuna gömme (`ml/modeli_oyuna_aktar.py`)
```
python ml/modeli_oyuna_aktar.py                 # C=1, hedef duyarlılık 0.8
```
- Karar eşiği ROC eğrisinden seçilir: oyuncuya göre CV tahminlerinde duyarlılığı en az %80 olan
  en yüksek eşik (bırakacak oyuncuyu kaçırmak, gereksiz kolaylaştırmaktan daha maliyetli).
  Çıktılar: `sonuclar/zeynep/esik_secimi_roc.png`, `esik_tablosu.csv`.
- Model tüm veriyle eğitilir ve `game/js/model.js` dosyasına yazılır (elle değiştirilmez).
- `game/js/churn.js`, her deneme bitince `on_isleme.py` ile aynı öznitelikleri hesaplar ve
  `sigmoid(w·x + b)` ile bırakma olasılığını verir. Oyuncu istatistikleri tarayıcıda (`kv_stats`) tutulur.
- Dinamik zorluk yalnızca `ROUND: 2` ve A/B grubu `acik` iken çalışır: olasılık eşiği aşınca
  `difficulty` 0.15 düşer (en az 0.6). Değer olay tablosundaki `difficulty` sütununa yazılır.
  1. turda oyunun davranışı değişmez.
- Hata ayıklama: `?debug` adresinde panelde `p`, eşik ve zorluk görünür; `?debug&round=2` 2. turu dener
  (localhost'ta kayıt veritabanına gitmez).

### 2. tura geçiş
1. Gerekirse en güncel 1. tur verisiyle `on_isleme.py` ve `modeli_oyuna_aktar.py`'yi yeniden çalıştır.
2. `game/js/config.js`: `GAME_VERSION: 'tur2'`, `ROUND: 2`.
3. `game` klasörünü Netlify'a yeniden yükle.
4. Bağlantıyı **1. turda oynamamış** kişilere gönder. Oyuncular rastgele `acik` / `kapali` gruplarına düşer.

## İzleme ve yeniden eğitme (`ml/tur2_izleme.py`)
```
python ml/tur2_izleme.py data/events_rows.csv     # iki turun olaylarını içeren CSV
```
- 2. turdan çıkarılanlar: `data/tur2_test_oyunculari.txt` içindeki test oyunları ve 1. turda da
  oynamış oyuncular. 2. tur deneme tablosu `data/attempts_tur2.csv` olarak yazılır.
- **İzleme:** 1. tur modelleri 2. tur oyuncularında test edilir. Lojistik regresyon için oyuna
  gömülen modelin kendisi (`game/js/model.js` katsayıları) kullanılır. Sonuçlar `kapali` grup
  (oyun 1. turla aynı, temiz test) ve `acik` grup (model müdahale etti) için ayrı raporlanır.
- **Yeniden eğitme:** 2. tur oyuncuları GroupKFold ile katlara bölünür; her katta
  A = oyundaki model, B = 1. tur + diğer katlardaki 2. tur oyuncularıyla yeniden eğitilen model,
  aynı görülmemiş oyuncularda karşılaştırılır. Aynısı doğrusal regresyon için de yapılır.
- **Oyuncu tipleri:** 1. turun kümeleri sabit tutulur, 2. tur oyuncuları bu kümelere atanır.
- Çıktılar `sonuclar/zeynep/tur2/`.

## Olay mantığı (etiketler için)
- Bir deneme (`attempt_id`) `level_start` ile başlar; `death` ya da `level_complete` ile biter.
- İkisi de yoksa oyuncu deneme sürerken ayrılmıştır.
- Yeni deneme yalnızca oyuncu butona basınca başlar, böylece ölünce ayrılan oyuncu
  için boş bir deneme oluşmaz.
- `reaction_ms`: engelin 260 px yaklaşmasından zıplamaya kadar geçen süre; yakında engel yoksa boş.
