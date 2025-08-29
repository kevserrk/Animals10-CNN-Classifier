#Gerekli Kütüphaneleri Ekleme
import os, zipfile, shutil, random  #  yol/klasör işlemleri , .zip açma ve  shutil  kopyalama/silme vb. işemler için 
import numpy as np                  
import tensorflow as tf             
from tensorflow.keras.preprocessing.image import ImageDataGenerator  # data augmentation, train/validation olarak bölmek için
from tensorflow.keras import layers, models   #katmanlar ve model kurmada kullanmak için .
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau  # Eğitim kontrolünde early stopping, en iyi ağı kaydetme, LR düşürme)
import matplotlib.pyplot as plt      
from sklearn.metrics import confusion_matrix, classification_report   
import itertools               

# Yol Ayarları 
ZIP_PATH = "/Users/kevserrkahraman/Downloads/archive.zip"    # Veri kümesinin zip dosyasının bulunduğu yol 
WORK_DIR = "./animals10_workdir"                            # Çalışma klasörü
EXTRACT_DIR = os.path.join(WORK_DIR, "extracted")           # Zip dosyasının açılacağı klasör
DATA_ROOT = os.path.join(EXTRACT_DIR, "raw-img")            

os.makedirs(EXTRACT_DIR, exist_ok=True)                     # EXTRACT_DIR yoksa oluşturma

#  Zipi Açma
if not os.path.exists(DATA_ROOT):                           # Eğer veri daha önce çıkarılmamışsa
    with zipfile.ZipFile(ZIP_PATH, 'r') as z:               # zipfile ile zipi açma
        z.extractall(EXTRACT_DIR)                           # Dosyaları EXTRACT_DIR içine çıkarmak için
    print("Zip çıkarıldı:", EXTRACT_DIR)
else:
    print("Zip önceden çıkarılmış görünüyor:", DATA_ROOT)    # Veri daha önce çıkarıldıysa uyarı yazdırılır

#  Temel Parametreleri Belirleme
IMG_SIZE = (128, 128)    # Görüntüler bu boyuta yeniden boyutlandırılacak
BATCH_SIZE = 128          # Eğitimde aynı anda işlenecek görüntü sayısı
VAL_SPLIT = 0.2          # Verinin %20'si doğrulama için ayrılır
SEED = 42                # Rastgelelik için
NUM_CLASSES = 10         # Animals10 veri kümesindeki toplam sınıf sayısı

#  Data Augmentation ve Split 
train_datagen = ImageDataGenerator(
    rescale=1./255,            #Görüntüdeki piksel değerlerini 0–255 aralığından 0–1 aralığına dönüştürür. Bu, modelin daha hızlı ve kararlı öğrenmesini sağlar.
    width_shift_range=0.15,    #  Yatayda rastgele %15 kaydırma
    height_shift_range=0.15,   #  Dikeyde rastgele %15 kaydırma
    
    horizontal_flip=True,      #  Görüntüyü yatay eksende çevirme
    brightness_range=(0.8,1.2),#  Parlaklığı %80–%120 arası rastgele değiştirme
    validation_split=VAL_SPLIT # Veriyi train/validation olarak böler (%80 train, %20 val)
)
# Doğrulama verisi için sadece rescale yapılır, augmentation yapılmaz, Çünkü doğrulama setinde modelin gerçek performansını görmek isteriz, veriyi bozmak istemeyiz.
val_datagen = ImageDataGenerator(
    rescale=1./255,           # Piksel değerleri [0,1] aralığına getirilir.
    validation_split=VAL_SPLIT # Verinin %20'si validation için ayrılır.
)
# Train seti için generator oluşturulur
train_gen = train_datagen.flow_from_directory(
    DATA_ROOT,                # Veri kök klasörü 
    target_size=IMG_SIZE,     # Resimleri modelin istediği boyuta getirme 
    batch_size=BATCH_SIZE,    # Her batch'te 32 resim kullanılacak
    class_mode='categorical', # Çok sınıflı problem -> etiketler one-hot kodlanır
    subset='training',        # Bu generator train verisini kullanır
    seed=SEED,                # Rastgelelik için sabit seed 
    shuffle=True              # Eğitim sırasında veriler karıştırılır  
)  

# Validation seti için generator oluşturulur
val_gen = val_datagen.flow_from_directory(
    DATA_ROOT,                # Veri kök klasörü
    target_size=IMG_SIZE,     # Resim boyutu yine aynı
    batch_size=BATCH_SIZE,    # Her batch'te 32 resim
    class_mode='categorical', # Çok sınıflı problem
    subset='validation',      # Bu generator validation verisini kullanır
    seed=SEED,                # Train/val split aynı şekilde tekrar edilsin
    shuffle=False             # Confusion matrix / rapor için sıra korunur y_true ile y_pred eşleşsin
)

# Klasör isimleri ile indekslerin eşleştirilmesi
class_indices = train_gen.class_indices      # örneğin :{'cat':0, 'dog':1, ...}
idx_to_class = {v: k for k, v in class_indices.items()}  # Ters çevrilmiş hali: {0:'cat', 1:'dog', ...}
print("Sınıf indeksleri:", class_indices)
#MODEL OLUŞTURULMASI 
def build_model(input_shape=(224,224,3), num_classes=10):
    # Sequential API ile katmanları sırayla ekleyerek model tanımlıyoruz
    model = models.Sequential([

        layers.Input(shape=input_shape),  # Girdi boyutu: (yükseklik, genişlik, kanal)

        #  1. Blok 
        layers.Conv2D(32, (3,3), padding='same'),  # 32 filtreli 3x3 convolution
        layers.BatchNormalization(),               # Aktivasyonları normalize ederek eğitimi hızlandırır
        layers.ReLU(),                             # ReLU aktivasyonu (negatif değerleri sıfırlar, doğrusal olmayanlık katar)
        layers.Conv2D(32, (3,3), padding='same'),  # Aynı boyutta bir conv daha ,özellik çıkarımı derinleşir
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D(),                     # 2x2 pooling -> boyutu küçültür, özniteliklerin özetini alır
        layers.Dropout(0.2),                       # %20 nöronu kapatarak overfitting riskini azaltır

        # 2. Blok 
        layers.Conv2D(64, (3,3), padding='same'),  # 64 filtre  daha karmaşık özellikler öğrenilir
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.Conv2D(64, (3,3), padding='same'),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D(),
        layers.Dropout(0.3),


        # Convolution katmanlarından sonra gelen tam bağlantılı  bölüm, burada özellikler sınıf tahminlerine dönüştürülüyor
        
        layers.GlobalAveragePooling2D(),           # Son feature map'i global ortalama ile vektöre dönüştürür
        layers.Dense(256),                         # Conv katmanlardan çıkan  feature ları birleştirip öğrenilen temsil oluşturur
        layers.ReLU(),                             # Aktivasyon
        layers.Dropout(0.5),                       # %50 dropout -> son kısımda güçlü regularization
        layers.Dense(num_classes, activation='softmax') ])  #Son katman: her sınıf için olasılık üretir, en yüksek olan sınıf tahmin edilir
    return model


# Modeli inşa etme (girdi boyutu dataset'e göre, sınıf sayısı Animals10 için 10)
model = build_model(input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3), num_classes=NUM_CLASSES)

# Modeli derleme: optimizer, loss ve diğer metrikler
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),  # Adam optimizer, başlangıç öğrenme oranı 0.001
    loss='categorical_crossentropy',   # Çok sınıflı problem + one-hot etiket için uygun kayıp fonksiyonu
    metrics=['accuracy']               # Eğitim sırasında doğruluk metriğini takip et
)

# Modelin özetini yazdırma: katman isimleri, çıkış şekilleri, parametre sayıları
model.summary()
# En iyi modelin kaydedileceği dosya yolu
ckpt_path = os.path.join(WORK_DIR, "best_model.keras")  

callbacks = [
    # Eğitim sırasında val_accuracy uzun süre iyileşmezse  eğitimi durdurur
    EarlyStopping(monitor='val_accuracy', patience=5, mode='max', restore_best_weights=True),

    # Eğitim boyunca en iyi val_accuracy elde eden modeli kaydeder 
    ModelCheckpoint(ckpt_path, monitor='val_accuracy', mode='max', save_best_only=True, verbose=1),

    # Doğrulama kaybı val_loss 4 epoch boyunca iyileşmezse,öğrenme oranını yarıya düşürür → modelin sıkıştığı yerden çıkmasına yardımcı olur
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, verbose=1)
]

EPOCHS = 8  # Eğitim yapılacak maksimum epoch sayısı

# Modeli eğitme
history = model.fit(
    train_gen,                # Eğitim verisi generator
    validation_data=val_gen,  # Doğrulama verisi eneratoru
    epochs=EPOCHS,            # Toplam epoch sayısı
    callbacks=callbacks       # Eğitim sürecini kontrol eden yardımcı fonksiyonlar
)

def plot_training(history):
    # Accuracy
    plt.figure()
    plt.plot(history.history['accuracy'], label='train_acc')
    plt.plot(history.history['val_accuracy'], label='val_acc')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Train vs Validation Accuracy')
    plt.legend()
    plt.show()

    # Loss
    plt.figure()
    plt.plot(history.history['loss'], label='train_loss')
    plt.plot(history.history['val_loss'], label='val_loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Train vs Validation Loss')
    plt.legend()
    plt.show()

plot_training(history)
        
# DOĞRULAMA VERİSİ ÜZERİNDE TAHMİNLER 

val_gen.reset()                                    # Doğrulama generatorunu  başa sarmk için (aynı sırayla tahmin yapmak için)
pred_probs = model.predict(val_gen, verbose=1)     # Model doğrulama verisi için olasılık tahminleri yapar
y_pred = np.argmax(pred_probs, axis=1)             # En yüksek olasılığa sahip sınıf = modelin tahmini
y_true = val_gen.classes                           # Gerçek etiketler

# Sınıf isimlerini indeks -> etiket olarak dönüştür (örneğin: 0:'cat', 1:'dog', ...)
target_names = [idx_to_class[i] for i in range(NUM_CLASSES)]

# Confusion Matrix hesaplama ve sınıflandırma raporu yazdırma
cm = confusion_matrix(y_true, y_pred)              # Confusion Matrix
print(classification_report(y_true, y_pred, target_names=target_names))  # Precision, Recall, F1, Accuracy raporu

#CONFUSION MATRIX GÖRSELLEŞTİRME 

def plot_confusion_matrix(cm, classes, normalize=False, title='Confusion matrix'):
    # Eğer normalize=True ise her değeri satır toplamına böl 
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1, keepdims=True)

    plt.figure(figsize=(8,6))
    plt.imshow(cm, interpolation='nearest')        # Matris görselleştirme 
    plt.title(title)
    plt.colorbar()                                 
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45, ha='right')  
    plt.yticks(tick_marks, classes)                             

    # Hücrelere sayısal değerleri yazdır (normalize=True ise oran, değilse ham sayı)
    fmt = '.2f' if normalize else 'd'
    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j], fmt),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")

    plt.ylabel('Gerçek etiket')                    
    plt.xlabel('Tahmin edilen etiket')             
    plt.tight_layout()
    plt.show()

# # Confusion Matrix'i kaç örnek doğru/yanlış tahmin edildi olarak görselleştirme
plot_confusion_matrix(cm, target_names, normalize=False, title='Confusion Matrix (Counts)')

# Normalize edilmiş  Confusion Matrix çizme
plot_confusion_matrix(cm, target_names, normalize=True, title='Confusion Matrix (Normalized)')
from tensorflow.keras.preprocessing import image

def predict_image(img_path, model, class_map, img_size=(224,224)):
    # class_map: {index: class_name} → modelin çıkardığı sınıf indeksini isimle eşleştirmek için
    
    # Resmi yükleme ve modelin beklediği boyuta getirme
    img = image.load_img(img_path, target_size=img_size)
    # Resmi numpy arraye çevirme 
    x = image.img_to_array(img)
     # Piksel değerlerini [0,1] aralığına ölçekleme 
    x = x / 255.0
    # Batch boyutuna uygun hale getirme (1, h, w, c)
    x = np.expand_dims(x, axis=0)
    # Model ile tahmin yap
    preds = model.predict(x)
    # En yüksek olasılığa sahip sınıfın indeksini bulma
    top_idx = np.argmax(preds[0])
    # İndeksi sınıf ismine çevirme
    class_name = class_map[top_idx]
    # Olasılığı alma
    confidence = float(preds[0][top_idx])
    # Tahmin edilen sınıf adı, olasılık ve tüm olasılık vektörünü döndürme
    return class_name, confidence, preds[0]