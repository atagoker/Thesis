# AtaScope Slayt Özetleri

29 slayt için kısa Türkçe anlatım rehberi.

## 01 Tezin konusu ve AtaScope

Bu tez, rulman titreşimlerinden arıza tespiti yapan bir modeli yeni çalışma koşullarına, yeni koşullardaki verilerin etiketlerini kullanmadan uyarlamayı araştırıyor. AtaScope, bu yöntemi çalıştırmak ve sonuçlarını izlemek için geliştirdiğimiz masaüstü uygulamasıdır.

## 02 İlk sunumdan bugüne ilerleme

İlk sunumda henüz eğitilmiş modelimiz yoktu. Artık eğitilmiş modellerimiz, kontrollü karşılaştırmalarımız, çalışan bir masaüstü arayüzümüz ve İngilizce tez taslağımız var.

## 03 Yeni koşullarda devreye alma problemi

Model, etiketli kaynak verilerde öğreniyor fakat hız veya yük değişince titreşim sinyalleri de değişiyor. Araştırma sorumuz, etiketsiz hedef verilerin modele yalnızca ek eğitim ve ağırlık ortalaması uygulamaktan daha fazla yarar sağlayıp sağlamadığıdır.

## 04 Uygulanan sistemin akışı

Önce sinyalleri hazırlayıp kaynak modeli eğitiyoruz, ardından etiketsiz hedef sinyallerle öğretmen–öğrenci uyarlaması yapıyoruz. Eğitimi tamamlayıp modeli sabitledikten sonra ayrı tutulan etiketlerle sonuçları değerlendiriyoruz.

## 05 Yöntemin bilimsel temelleri

Mean Teacher, öğretmen modelin ağırlıklarını öğrenci ağırlıklarının hareketli ortalamasıyla güncelleme fikrini veriyor, FixMatch ise güvenilir tahminlerle öğrenmeye temel oluyor. CAT ve diğer çalışmalar araştırmayı yönlendiriyor fakat burada CAT yönteminin tamamını yeniden üretmiyoruz.

## 06 İki ayrı veri seti

CWRU ile dört sınıflı bir başlangıç çalışması, Paderborn ile sağlıklı ve arızalı ayrımı yapan daha kapsamlı bir çalışma yürüttük. Bu iki deney birbirinden bağımsızdır ve CWRU üzerinde eğitip Paderborn üzerinde aktarım yaptığımız anlamına gelmez.

## 07 Rulmanların gruplara ayrılması

32 fiziksel rulmanı kaynak eğitim, kaynak doğrulama, hedef uyarlama ve son değerlendirme gruplarına ayırdık, böylece aynı rulman farklı rollerde bulunmuyor. Değerlendirmede yalnızca bir bağımsız sağlıklı rulman bulunması, sonuçların genellenebilirliğini sınırlıyor.

## 08 Çalışma koşulları arasındaki farklar

Kaynak koşul 1500 rpm hız, 0,7 Nm tork ve 1000 N kuvvet kullanıyor. Hedef deneylerde bu değişkenlerden birini değiştiriyoruz ve her deneyi ilgili tohum için aynı başlangıç modelinden başlatıyoruz.

## 09 Titreşim sinyalinin hazırlanması

Paderborn sinyalini nominal 64 kHz örneklemeden 16 kHz değerine indirip 2048 örneklik pencerelere bölüyor ve her pencereyi kendi ortalama ve standart sapmasıyla normalleştiriyoruz. Tipik dört saniyelik kayıttan 31 pencere çıkıyor, ancak gömülü zaman eksenindeki tutarsızlıklar hâlâ bir veri sınırlamasıdır.

## 10 Kaynak sinir ağı modeli

Küçük bir tek boyutlu evrişimli sinir ağı, her titreşim penceresinden sağlıklı veya arızalı sınıfına ait bir skor üretiyor. Kayıttaki pencere skorlarının ortalaması 0,5 veya üzerindeyse kayıt arızalı kabul ediliyor ve bu skor kalibre edilmiş fiziksel arıza riski anlamına gelmiyor.

## 11 Öğretmen–öğrenci uyarlaması

Öğretmen model, daha az bozulan hedef sinyal için bir sınıf tahmini üretiyor ve güveni en az 0,90 ise bu tahmini sözde etiket olarak kabul ediyoruz. Öğrenci daha fazla bozulan sinyalde aynı sınıfı öğrenirken kaynak verilerin gerçek etiketleriyle öğrenmeye devam ediyor.

## 12 Bir eğitim adımında olanlar

Öğrenci, kaynak verilerdeki hata ile kabul edilen hedef sözde etiketlerindeki hatanın ağırlıklı toplamını azaltıyor. Öğretmenin ağırlıkları yüzde 99 önceki öğretmen ve yüzde 1 güncel öğrenci ağırlığıyla yenileniyor, kabul edilen sözde etiket yoksa hedef kaybı sıfır oluyor.

## 13 Adil karşılaştırma için kontrol yöntemleri

Başlangıç modelini, yalnızca ek kaynak eğitimi alan modeli, kaynak eğitimiyle birlikte ağırlık ortalaması kullanan modeli ve öğretmen–öğrenci yöntemini karşılaştırıyoruz. Kritik karşılaştırma son iki yöntem arasındadır, çünkü aynı sayıda kaynak güncellemesiyle hedef verinin ek katkısını ayırmaya çalışıyoruz.

## 14 Tamamlanan deney planı

Üç rastgele tohum, üç hedef koşul ve dört yöntem toplam 36 temel sonuç veriyor. Her uyarlama 10 epoch ve 730 kaynak güncellemesi sürüyor, değerlendirme etiketlerini eğitim bittikten sonra açıyoruz.

## 15 CWRU başlangıç sonuçları

CWRU çalışmasında öğretmen–öğrenci yöntemi ortalama yüzde 86,07 pencere macro F1, kaynak EMA kontrolü ise yüzde 86,11 elde etti. Bu pilot deney, öğretmen–öğrencinin eşleştirilmiş kontrol yöntemine üstünlüğünü göstermiyor.

## 16 Paderborn genel sonuçları

Paderborn çalışmasında öğretmen–öğrenci yöntemi başlangıç modele göre 10,04 yüzde puan daha yüksek kayıt macro F1 elde etti. Ancak kaynak EMA kontrolünden 0,46 yüzde puan düşük kaldığı için iyileşmenin etiketsiz hedef veriden geldiğini söyleyemiyoruz.

## 17 Sonuçların koşula göre değişmesi

Öğretmen–öğrenci modelinin ortalama macro F1 değeri düşük hızda yüzde 64,99, düşük torkta yüzde 100 ve düşük kuvvette yüzde 34,15 oldu. Genel ortalama, yöntemin özellikle düşük kuvvet koşulunda zorlandığını gizleyebiliyor.

## 18 Yüksek güvenli yanlış sözde etiketler

Düşük kuvvet koşulunda model, bazı yanlış sözde etiketleri çok yüksek güvenle kabul ediyor. Bu sonuç, yalnızca yüksek güven eşiği kullanmanın yanlış bilgiden öğrenmeyi önlemeye yetmediğini gösteriyor.

## 19 Arızaları gerçekten yakalayabilmek

Düşük kuvvet koşulunda sabit karar eşiğiyle gerçek arızaların yalnızca yüzde 21,33’ü yakalanıyor. Sağlıklı verilerde yanlış alarm görülmemesine rağmen bu sonuç yalnızca bir sağlıklı değerlendirme rulmanına dayanıyor ve güçlü bir genel güvenilirlik kanıtı oluşturmuyor.

## 20 AtaScope masaüstü çalışma alanı

Bu ekran, Python ve PyTorch kullanan, Qt Widgets ile geliştirdiğimiz yerel masaüstü uygulamasını gösteriyor. Veri inceleme, model çalıştırma ve sonuç görüntüleme aynı arayüzde bulunuyor, kayıtlı deney sonuçları yeni çalıştırmalardan ayrı tutuluyor.

## 21 Tek bir kaydın tahmini

Uygulama, düşük hız koşulundaki KA22 titreşim kaydını 31 pencereye bölüyor ve ortalama 0,8903 arızalı sınıf skoru hesaplıyor. Bu bir kayıt dosyası üzerinde tahmin örneğidir ve canlı sensör ölçümü ya da yüzde 89 fiziksel arıza riski anlamına gelmez.

## 22 Eğitimi canlı izleme

Ekranda eğitim sürerken batch ilerlemesini, kaynak ve hedef kayıplarını, sözde etiket kabul oranını ve öğretmen–öğrenci uyuşmazlığını görüyoruz. Bunlar gerçek eğitim olaylarıdır, ancak kabul oranı hedef veride doğruluk oranı değildir ve hedefin gerçek etiketleri eğitimden uzak tutulur.

## 23 Kayıtlı deneyleri karşılaştırma

Bu ekran, düşük hız koşulunda aynı değerlendirme rulmanları üzerindeki dört yöntemin üç tohumluk kayıtlı sonuçlarını karşılaştırıyor. Gösterilen değerler daha önce tamamlanan çalışmaya aittir ve yeni başlatılan her eğitim oturumunun otomatik değerlendirmesi değildir.

## 24 Yazılımın doğrulanması

Bu sunum sürümü, 26 geçen yazılım testini ve aynı eğitim akışında elde edilen tekrar üretilebilirlik kontrollerini raporluyor. Testler veri gruplarının ayrılması ve öğretmen güncellemeleri gibi yazılım davranışlarını kontrol ediyor, yüksek teşhis başarısını tek başına kanıtlamıyor.

## 25 Yaklaşık yüzde 60 ilerleme

Çalışan veri işleme, modeller, kontrollü deneyler ve tez taslağı önemli bir ara aşamaya ulaştığımızı gösteriyor. Yüzde 60 ifadesi yaklaşık bir iş planı değerlendirmesidir, model doğruluğu veya danışmanın onayladığı resmî tamamlanma oranı değildir.

## 26 Kalan araştırma ve yazım işleri

Sözde etiket ve sinyal bozma seçeneklerinin etkisini ayrı deneylerle incelemek, mümkünse bağımsız doğrulama yapmak ve veri zaman bilgilerini netleştirmek gerekiyor. Ardından danışmanla son kapsamı belirleyip tez metnini ve kurum biçimlendirmesini tamamlayacağız, hedef test etiketlerini model veya eşik seçmek için kullanmayacağız.

## 27 Şu anki bilimsel sonuç

Veriyi işleyen, modeli eğiten ve tahmin üreten sistem çalışıyor, ancak etiketsiz hedef verilerin eşleştirilmiş kontrol modele ek yararı henüz gösterilmiş değil. En belirgin sorun, düşük kuvvet koşulunda yüksek güvenle üretilen yanlış sözde etiketlerdir.

## 28 Yöntem kaynakları

Bu slayt, öğretmen–öğrenci yaklaşımı, güven eşiğiyle öğrenme ve model kalibrasyonu için yararlandığımız temel makaleleri topluyor. Kaynaklar yöntemimizin dayanaklarını açıklıyor, bu yayınlardaki bütün yöntemleri birebir uyguladığımız anlamına gelmiyor.

## 29 Veri ve proje kaynakları

Bu slayt CWRU ve Paderborn veri kaynaklarını, veri setlerini açıklayan yayınları ve proje kodunun GitHub adresini veriyor. Sonuçların hangi veri ve kod sürümüne dayandığını izleyebilmek, çalışmayı tekrar üretmek açısından önemlidir.
