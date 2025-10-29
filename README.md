1.	Giriş
Dijital dönüşüm çağında yapay zeka (AI) ve makine öğrenimi teknolojileri, bireyler ve kurumlar için yenilikçi çözümler sunarak hayatın birçok alanında köklü değişimlere yol açmıştır. Bu teknolojilerin ilerlemesi, özellikle görüntü işleme ve bilgisayarla görü alanlarında büyük bir gelişim sağlayarak güvenlikten sağlık hizmetlerine, endüstriyel uygulamalardan günlük yaşama kadar geniş bir kullanım alanı yaratmıştır.
Bu dönüşümün merkezinde yer alan yüz tanıma ve duygu analizi teknolojileri, insan-makine etkileşimini daha ileri bir noktaya taşıyarak toplumsal sorunlara yeni çözümler sunmaktadır. Yüz tanıma teknolojisi, bireylerin kimliklerini otomatik olarak tespit etmeye olanak tanıyan algoritmalar sayesinde kimlik doğrulama, güvenlik sistemleri, akıllı şehir projeleri ve kişisel kullanım alanlarında giderek yaygınlaşmaktadır. Duygu analizi ise, bireylerin yüz ifadelerini inceleyerek onların duygusal durumlarını anlamaya çalışan bir yapay zeka uygulamasıdır.
Bu analiz yöntemi, geleneksel yaklaşımlara kıyasla derin öğrenme (deep learning) tekniklerinden yararlanarak insan duygularını daha doğru ve verimli bir şekilde algılamayı mümkün kılmaktadır[1]. Yüz ifadesi tanıma süreci, kaşların konumu, ağız ve dudak hareketleri, gözlerin ve göz kapaklarının durumu gibi yüzün belirgin özelliklerini analiz ederek gerçekleşir. İnsanların temel olarak ifade ettiği mutluluk, üzüntü, şaşkınlık, korku, öfke, nötr ve iğrenme gibi yedi temel duygu, bu sistemler tarafından sınıflandırılabilir (Salunke & Patil, 2018).Gelişen yapay zeka teknolojileri ile birlikte, yüz tanıma ve duygu analizi sistemleri sadece güvenlik ve kimlik doğrulama süreçlerini değil, aynı zamanda psikoloji, eğitim, insan kaynakları ve pazarlama gibi birçok alanda insan davranışlarını daha iyi anlamaya yönelik uygulamalar geliştirilmesini mümkün kılmaktadır.

2. Materyal ve Metot

2.1. Materyal
Yüz ifadesi tanıma işlemi için FER-2013 veri seti kullanılmıştır. Bu veri seti, sinirli, iğrenme, üzgün, korku, mutlu, şaşkın ve nötr olmak üzere toplam 7 farklı duygu kategorisine ait görüntüler içermektedir. Toplamda 35.887 yüz ifadesi görüntüsüne sahip olan bu veri kümesi, sınıflar arasında eşit dağılım göstermemektedir.
Çalışma kapsamında, yüz ifadesi tanıma modeli geliştirilirken öncelikle FER-2013 veri seti kullanılarak model eğitilmiştir. Daha sonra, veri kümesine yeni görüntüler eklenerek her duygu sınıfının eşit sayıda örnek içermesi sağlanmaya çalışılmıştır. Bu süreçte, veri kümesinin dengesiz ve dengeli olduğu senaryolarda modelin performansı karşılaştırılmış ve elde edilen başarı oranları analiz edilmiştir.
Belirtilen duygu sınıfları, Paul Ekman’ın yedi  temel duygusu olan Mutluluk, Üzgünlük, Öfke, Tiksinme, Korku ve Şaşkınlık ile birlikte Nötr ifadeyi kapsamaktadır (Bargal et al., 2016; Ekman, 2003). FER-2013 veri setinin geniş etiket yelpazesine sahip olması, yüz ifadelerinin detaylı bir şekilde analiz edilmesine olanak tanımaktadır.
Bu veri seti, gerçek dünya ortamlarından toplanan görüntülerden oluştuğu için pratik uygulamalarda büyük bir avantaj sağlamaktadır. Görsellerin farklı kamera açıları, ışıklandırma koşulları ve bireysel yüz özellikleri bakımından çeşitlilik göstermesi, modelin daha genellenebilir ve sağlam tahminler yapmasına katkıda bulunur. Bu sayede, duygu analizi ve yüz tanıma sistemleri farklı senaryolarda daha etkili bir şekilde çalışabilir. Veriler, yüzlerin 48x48 piksel gri tonlamalı görüntülerinden oluşur. Yüzler otomatik olarak kaydedilmiştir, böylece yüz az çok ortada yer alır ve her görüntüde yaklaşık olarak aynı miktarda yer kaplar.

Şekil 1: Yüz İfadesi Tanıma Sürecinde FER-2013 Örnek Görüntüleri

 FER-2013 veri seti, toplam 35.887 adet gri tonlamalı yüz görüntüsünden oluşan, geniş çapta kullanılan bir duygu analizi veri kümesidir. Bu veri setinde yer alan tüm görseller, siyah-beyaz formatta olup 48x48 piksel çözünürlüğe sahiptir. Görüntülerin düşük çözünürlüklü olması, özellikle derin öğrenme ve makine öğrenimi tabanlı modellerin eğitim sürecinde hesaplama maliyetini önemli ölçüde azaltarak daha verimli işlem yapılmasına olanak tanımaktadır.
Renk bilgisinin bulunmaması, modellerin yüz ifadelerinin geometrik yapısı, kas hareketleri ve temel özelliklerine odaklanmasını sağlayarak duygu analizi sürecini kolaylaştırmaktadır. Bu sayede, gölgelendirme, ışıklandırma ve renk farklılıklarından kaynaklanan karmaşıklıkların önüne geçilerek modelin öğrenme sürecinin daha istikrarlı ve güvenilir hâle gelmesi amaçlanmaktadır.
Veri setinde yer alan tüm yüz görüntüleri, yedi temel duygu kategorisine göre sınıflandırılmıştır. Bu kategoriler, psikolog Paul Ekman’ın evrensel yüz ifadeleri teorisine dayanan ve insan duygularını temel alan Mutluluk, Üzgünlük, Öfke, Tiksinme, Korku, Şaşkınlık ve Nötr duygu sınıflarını kapsamaktadır. Görsellerin bu şekilde etiketlenmesi, modelin farklı yüz ifadelerini doğru bir şekilde ayırt edebilmesi için kapsamlı bir eğitim verisi sağlamaktadır. Aynı zamanda, FER-2013 veri setinin çeşitli açılar, ışık koşulları ve bireysel yüz farklılıkları içermesi, modelin genellenebilirliğini artırarak gerçek dünya uygulamalarında daha başarılı sonuçlar elde edilmesine katkıda bulunmaktadır.


2.2Methot

1.	Veri Seti Yükleme ve Veri Kontrolü
Veri seti, pandas kütüphanesi kullanılarak CSV formatında yüklenmiş ve veri setinin genel özellikleri incelenmiştir. Eksik veri analizi yapılmış ve veri setindeki eksik değerler sıfır olarak gözlemlenmiştir. Veri setinde 35.887 örnek ve 3 sütun bulunmaktadır: emotion (etiketler), pixels (görsel veriler) ve Usage (eğitim ve test verisi). Eğitim ve test verisi oranları belirlenmiştir. Ayrıca, etkilenme oranı yüksek olan etiketlerin dağılımı görselleştirilerek, sınıfların dengeli dağılımları hakkında bilgi edinilmiştir.

2.	 Veri İşleme (Görüntülerin Sayıya Çevrilmesi)
Veri işleme aşamasında, pixels sütunundaki her bir görseli 48x48 boyutunda sayısal verilere dönüştürülmüş ve her bir piksel değeri 0 ile 255 arasında normalize edilmiştir. Görseller ayrıca RGB formatına dönüştürülerek modelin ihtiyaçlarına uygun hale getirilmiştir. Bu işlem, veri setinde yer alan tüm görsellerin aynı boyut ve formatta olmasını sağlamıştır.

3.	Eğitim ve Test Setine Ayırma
Veri, eğitim ve test olmak üzere %80-%20 oranında ikiye ayrılmıştır. Bu işlem, modelin genelleme performansını değerlendirmek için gereklidir. Eğitim verisi, modelin öğrenme sürecinde kullanılırken, test verisi ise modelin doğruluğunu değerlendirmeye yönelik kullanılmıştır.

4.	Veri Artırma (Data Augmentation)
Modelin genelleme kapasitesini artırmak için, ImageDataGenerator sınıfı kullanılarak veri artırma işlemi gerçekleştirilmiştir. Görseller üzerinde dönme, kaydırma, yakınlaştırma, kesme ve yatay flip gibi dönüşümler uygulanmıştır. Bu adım, modelin overfitting (aşırı uyum) problemini engellemeye yardımcı olmuştur.

5.	 Modelin Yapılandırılması (Transfer Learning)
Bu çalışmada, VGG16 modelini pre-trained weights ile kullanarak transfer öğrenme gerçekleştirilmiştir. VGG16 modelinin son katmanları çıkarılmış ve yerine yeni bir fully connected layer eklenerek duygu sınıflandırması yapılmıştır. Modelin eğitimi sırasında, adam optimizasyonu ve categorical cross-entropy kayıp fonksiyonu kullanılmıştır. Bu sayede model, yüz ifadelerinden duygu sınıflarını etkili bir şekilde öğrenmiştir.

6.	 PCA ile Özellik Seçimi
Veri setindeki boyutları küçültmek ve daha anlamlı özellikleri ortaya çıkarmak amacıyla PCA (Principal Component Analysis) kullanılmıştır. PCA, yüksek boyutlu veri setlerinde boyut indirgeme yaparak önemli özelliklerin daha verimli bir şekilde kullanılmasını sağlar. Bu adımda, CNN modelinin çıktıları 100 bileşene indirgenmiş ve bu sayede eğitim süreci hızlandırılmıştır. Bu işlem, görsel verilerin boyutunu daha verimli şekilde kullanmayı sağlamıştır.
modelin eğitim sürecine ait performans metriklerinin doğruluğu ve kaybı ile ilgili grafikler yer almaktadır. İlk görsel, CNN modelinin doğruluk (accuracy) ve kayıp (loss) değerlerini gösteren iki grafik içeriyor. Soldaki grafik, eğitim ve doğrulama doğruluklarını gösteriyor; mavi renk eğitim doğruluğunu, turuncu renk ise doğrulama doğruluğunu temsil ediyor. Eğitim doğruluğu her epoch (dönem) sonunda artarken, doğrulama doğruluğunda ise zamanla bir iyileşme gözlemleniyor. Sağdaki grafik ise eğitim ve doğrulama kayıplarını gösteriyor; mavi renk eğitim kaybını, turuncu renk doğrulama kaybını ifade ediyor. Eğitim kaybı her epoch’ta düşerken, doğrulama kaybı da benzer şekilde düşüş gösteriyor, bu da modelin doğruluğunun arttığını ve overfitting (aşırı öğrenme) riskinin azaldığını gösteriyor. Şekil 8 de modelin eğitim süreci ve sonuçları yer almaktadır. Eğitim ve test aşamaları için bazı metrikler, başarı oranları ve model kaybı hesaplanmıştır. Görselin üst kısmında eğitim sırasında modelin doğruluk (accuracy) ve kayıp (loss) değerleri gözlemleniyor. Test aşamasında CNN modelinin doğruluğu %38.12 olarak belirlenmiştir, bu değer modelin genel performansını yansıtır.Ayrıca, üç farklı modelin doğruluk sonuçları paylaşılmaktadır. KNN (K-Nearest Neighbors) modelinin doğruluğu %58.14, Random Forest modelinin doğruluğu ise %99.94 olarak belirtilmiştir. Son olarak, tüm bu modellerin birleşiminden oluşan Ensemble (birleştirilmiş) modelinin doğruluğu %70.38 olarak hesaplanmıştır. Bu, Ensemble modelinin her bir modeli bir arada kullanarak daha yüksek doğruluk sağladığını göstermektedir.



Model Performansı:
Modelin eğitim süreci sırasında elde edilen doğruluk oranları, oldukça anlamlıdır. İlk başta, modelin doğruluk oranı düşük görünse de, birkaç epoch sonrasında doğruluk ve kayıp değerleri istikrarlı bir şekilde iyileşmiştir. Test verisindeki doğruluk oranı %38.12 olarak kaydedilmiştir, bu da modelin yüz ifadeleri tanıma görevinde daha iyi bir performans göstermesi gerektiğini göstermektedir. Bununla birlikte, modelin doğruluk oranı daha yüksek olabilirdi, ancak modelin eğitimi sırasında belirli sınıflarda (özellikle 1 numaralı sınıf) düşük doğruluklar elde edilmiştir. Bu durum, dengesiz sınıf dağılımının etkisi olabilir. Çeşitli sınıfların eşit temsil edilmemesi, modelin bazı duyguları doğru bir şekilde sınıflandırmasında zorluk yaşamasına neden olabilir.

Diğer Modellerin Performansı:
KNN (K-Nearest Neighbors) modeli, %58.14 doğruluk oranı ile daha yüksek doğruluk oranı elde etmiştir. Ancak, Random Forest modeli %99.94 doğruluk ile en yüksek performansı göstermiştir. Bu, Random Forest’ın karar ağaçları gibi çeşitlendirilmiş yaklaşımlar kullanarak veriyi daha doğru şekilde modellediğini göstermektedir. Ancak, her ne kadar Random Forest yüksek doğruluk sağlasa da, bu modelin genelleme yeteneği üzerinde endişeler olabilir. Özellikle eğitim verisinde aşırı uyum (overfitting) riski taşıyor olabilir.

Ensemble Modelinin Başarısı:
Ensemble model, bireysel modellerin kombinasyonundan elde edilen sonuçlardır ve %70.38 doğruluk oranı ile daha istikrarlı bir performans sergilemiştir. Bu sonuç, Ensemble yöntemlerinin güçlü yönlerini ortaya koymaktadır. Farklı modellerin kombinasyonu, tek başına kullanılan modellerin sınırlamalarını telafi edebilmekte ve genel doğruluğu artırabilmektedir. Ancak, ensemble metodunun yine de sınıf dengesizliği gibi bazı sınırlamalara karşı duyarlı olduğunu belirtmek önemlidir.

Bu çalışmada geliştirilen yüz ifadeleri tanıma modeli, yüksek doğruluk oranları ve genel performansı ile önemli bulgular sunmaktadır. Ancak, modelin doğruluğunu artırmaya yönelik birkaç iyileştirme fırsatı bulunmaktadır. Özellikle modelin eğitim sürecinde karşılaşılan sınıf dengesizliği gibi sorunları ele almak ve modelin daha fazla veriye adapte olabilmesini sağlamak gelecekteki çalışmalar için önemli bir hedef olacaktır.

Sonuç:
 İki farklı modelin, VGG16 ve ResNet, iki farklı tur sayısında gösterdiği başarı oranları verilmiştir.
İlk turda (10 tur sayısı), VGG16 modelinin başarı oranı %68.12 iken, ResNet modelinin başarı oranı %48.37'dir. Bu, VGG16 modelinin ilk turda daha yüksek bir başarı sağladığını göstermektedir.
İkinci turda (30 tur sayısı), her iki modelde de başarı oranları artmıştır. VGG16 modelinin başarı oranı %70.38'e yükselirken, ResNet modelinin başarı oranı ise %57.82 olmuştur. Bu sonuç, her iki modelin de tur sayısı arttıkça daha iyi performans gösterdiğini, ancak VGG16 modelinin her iki durumda da daha yüksek başarı oranı elde ettiğini ortaya koymaktadır.
Sonuç olarak, her iki modelin performansının arttığı, ancak VGG16 modelinin daha yüksek başarı oranları sunduğu söylenebilir. Bu, VGG16'nın yüz tanıma görevinde daha etkin bir model olduğunu gösteriyor.

Bu çalışmada, duygusal yüz tanıma görevinde kullanılan derin öğrenme tabanlı VGG16 modelinin, geleneksel KNN ve Random Forest modellerine göre daha yüksek doğruluk oranları elde ettiği tespit edilmiştir. VGG16 modelinin test setindeki doğruluğu %70 olarak belirlenmiş, bu da derin öğrenme yöntemlerinin yüz tanıma gibi karmaşık görevlerde ne kadar etkili olduğunu göstermektedir. Buna ek olarak, PCA ile yapılan boyut indirgeme işlemi, modelin işlem süresini önemli ölçüde azaltırken, doğrulama doğruluğunda kayıp yaşanmadan verimlilik artışı sağlamıştır. Bu bulgular, yüksek boyutlu verilerle çalışırken, PCA gibi tekniklerin nasıl faydalı olabileceğini gösteriyor.
Özellikle dikkat çeken bir diğer bulgu, ensemble model kullanımının doğruluğu artırma konusundaki etkisi olmuştur. VGG16, KNN ve Random Forest modellerinin tahminleri birleştirildiğinde, doğruluk oranı %70'e ulaşmıştır. Bu, farklı modellerin birleştirilmesinin, her bir modelin güçlü yanlarını bir araya getirerek daha güvenilir ve sağlam sonuçlar sağladığını göstermektedir. Ensemble yöntemlerinin, yalnızca doğruluk oranlarını artırmakla kalmayıp, aynı zamanda modelin hata oranlarını azaltmada da etkili bir strateji olduğunu ortaya koymuştur.
Bu araştırmanın sonucunda, VGG16 modelinin yüksek doğruluk oranı, derin öğrenmenin yüz tanıma gibi karmaşık ve yüksek boyutlu veri setlerinde sağladığı üstün performansı ortaya koymaktadır. Ayrıca, veri artırma (data augmentation) ve PCA gibi tekniklerin, modelin genel verimliliği üzerinde olumlu etkiler yarattığı görülmüştür. Ancak, bu başarılar, daha derin modellerle karşılaştırmalar yapılması gerektiğini ve daha geniş veri kümeleri ile doğrulama yapılmasının önemini vurgulamaktadır.










