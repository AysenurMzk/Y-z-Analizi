import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from keras.models import Sequential
from keras.layers import Dense, GlobalAveragePooling2D, Dropout
from keras.optimizers import Adam
from keras.utils import to_categorical
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import accuracy_score
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
import seaborn as sns
from scipy import stats
from scipy.stats import ttest_ind, f_oneway
from keras.applications import VGG16
from tensorflow.keras.callbacks import ReduceLROnPlateau

# --------------------------
# 1. Veri Setini Yükleme ve İşleme
# --------------------------

data_path = 'fer2013.csv'
data = pd.read_csv(data_path)

# Veri setinin ilk 5 satırını kontrol etme
print(data.head())
data.info()

# Eksik verileri kontrol etme
missing_data = data.isnull().sum()
print(f"Eksik veri sayısı:\n{missing_data}")

# Etiketlerin dağılımını görselleştirme
unique_emotions = data['emotion'].value_counts()
print(f"Etiketlerin dağılımı:\n{unique_emotions}")
plt.figure(figsize=(10,6))
sns.countplot(x='emotion', data=data)
plt.title("Emotion Class Distribution")
plt.xlabel('Emotion Label')
plt.ylabel('Count')
plt.show()

# --------------------------
# 2. Ayrık Veri Analizi
# --------------------------

plt.figure(figsize=(10,6))
sns.boxplot(x=data['emotion'])
plt.title("Emotion Column Boxplot - Outlier Detection")
plt.show()

# Z-skoru ile ayrık veri tespiti
z_scores = stats.zscore(data.select_dtypes(include=[np.number]))
z_scores_abs = np.abs(z_scores)
threshold = 3
outliers = (z_scores_abs > threshold).all(axis=1)
outliers_count = np.sum(outliers)

print(f"Ayrık veri sayısı: {outliers_count}")
print(f"Ayrık veriler:\n{data[outliers]}")

# Ayrık verileri veri setinden çıkartıyoruz
data_cleaned = data[~outliers]
print(f"Temizlenmiş veri seti:\n{data_cleaned.head()}")

# --------------------------
# 3. Veri İşleme (Görüntüleri Sayıya Çevirme)
# --------------------------

def process_data(data):
    X = []
    y = []
    for i in range(len(data)):
        img = np.fromstring(data['pixels'][i], dtype=int, sep=' ').reshape(48, 48)
        X.append(img)
        y.append(data['emotion'][i])
    X = np.array(X).reshape(-1, 48, 48, 1)
    X = np.repeat(X, 3, axis=-1)
    y = to_categorical(y, num_classes=len(data['emotion'].unique()))
    return X, y

X, y = process_data(data_cleaned)
X = X / 255.0

# --------------------------
# 4. Eğitim ve Test Setine Ayırma
# --------------------------

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --------------------------
# 5. Veri Artırma (Data Augmentation)
# --------------------------

datagen = ImageDataGenerator(
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

# --------------------------
# 6. Transfer Learning ve Modelin Derinliği
# --------------------------

base_model = VGG16(weights='imagenet', include_top=False, input_shape=(48, 48, 3))
model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dense(512, activation='relu'),
    Dropout(0.5),
    Dense(len(data['emotion'].unique()), activation='softmax')
])

base_model.trainable = False
model.compile(optimizer=Adam(learning_rate=0.0001), loss='categorical_crossentropy', metrics=['accuracy'])

# --------------------------
# 7. Early Stopping ve Öğrenme Oranı Azaltma
# --------------------------

lr_reduction = ReduceLROnPlateau(monitor='val_loss', patience=3, factor=0.5, min_lr=0.000001)
early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

history = model.fit(datagen.flow(X_train, y_train, batch_size=64),
                    epochs=10,
                    validation_data=(X_test, y_test),
                    verbose=1,
                    callbacks=[early_stopping, lr_reduction])

# --------------------------
# 8. KNN ve Random Forest Modellerini Eğitmek için Özellik Çıkarımı
# --------------------------

cnn_features = model.predict(X_test)
cnn_features = cnn_features.reshape(cnn_features.shape[0], -1)

# --------------------------
# 9. PCA ile Özellik Seçimi
# --------------------------

pca = PCA(n_components=7)
X_pca = pca.fit_transform(cnn_features)
print(f"PCA sonrası özellik boyutu: {X_pca.shape}")

# --------------------------
# 10. KNN Modelinin Eğitilmesi (GridSearchCV ile)
# --------------------------

param_grid_knn = {'n_neighbors': [3, 5, 7, 9], 'weights': ['uniform', 'distance']}
knn_grid_search = GridSearchCV(KNeighborsClassifier(), param_grid_knn, cv=5)
knn_grid_search.fit(X_pca, np.argmax(y_test, axis=1))

print(f"En iyi parametreler (KNN): {knn_grid_search.best_params_}")
knn_best_model = knn_grid_search.best_estimator_
knn_predictions = knn_best_model.predict(X_pca)

# --------------------------
# 11. Random Forest Modelinin Eğitilmesi (GridSearchCV ile)
# --------------------------

param_grid_rf = {'n_estimators': [50, 100, 150], 'max_depth': [None, 10, 20, 30]}
rf_grid_search = GridSearchCV(RandomForestClassifier(), param_grid_rf, cv=5)
rf_grid_search.fit(X_pca, np.argmax(y_test, axis=1))

print(f"En iyi parametreler (Random Forest): {rf_grid_search.best_params_}")
rf_best_model = rf_grid_search.best_estimator_
rf_predictions = rf_best_model.predict(X_pca)

# --------------------------
# 12. CNN Modelinin Doğruluğunun Yazdırılması
# --------------------------

cnn_predictions = np.argmax(model.predict(X_test), axis=1)
cnn_accuracy = accuracy_score(np.argmax(y_test, axis=1), cnn_predictions)
print(f"CNN Model Doğruluğu: {cnn_accuracy * 100:.2f}%")

# --------------------------
# 13. KNN ve Random Forest Modelleri için Confusion Matrix ve Performans Ölçütleri
# --------------------------

from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

# KNN için Confusion Matrix ve Performans Ölçütleri
knn_cm = confusion_matrix(np.argmax(y_test, axis=1), knn_predictions)
knn_f1 = f1_score(np.argmax(y_test, axis=1), knn_predictions, average='weighted')
knn_precision = precision_score(np.argmax(y_test, axis=1), knn_predictions, average='weighted')
knn_recall = recall_score(np.argmax(y_test, axis=1), knn_predictions, average='weighted')

print(f"KNN Model Confusion Matrix:\n{knn_cm}")
print(f"KNN Model F1-Score: {knn_f1 * 100:.2f}%")
print(f"KNN Model Precision: {knn_precision * 100:.2f}%")
print(f"KNN Model Recall: {knn_recall * 100:.2f}%")

# Random Forest için Confusion Matrix ve Performans Ölçütleri
rf_cm = confusion_matrix(np.argmax(y_test, axis=1), rf_predictions)
rf_f1 = f1_score(np.argmax(y_test, axis=1), rf_predictions, average='weighted')
rf_precision = precision_score(np.argmax(y_test, axis=1), rf_predictions, average='weighted')
rf_recall = recall_score(np.argmax(y_test, axis=1), rf_predictions, average='weighted')

print(f"Random Forest Model Confusion Matrix:\n{rf_cm}")
print(f"Random Forest Model F1-Score: {rf_f1 * 100:.2f}%")
print(f"Random Forest Model Precision: {rf_precision * 100:.2f}%")
print(f"Random Forest Model Recall: {rf_recall * 100:.2f}%")

# --------------------------
# 14. Ensemble Modelinin Doğruluğunu Hesaplama
# --------------------------

final_predictions = []
for i in range(len(cnn_predictions)):
    votes = [cnn_predictions[i], knn_predictions[i], rf_predictions[i]]
    final_predictions.append(np.bincount(votes).argmax())

final_accuracy = accuracy_score(np.argmax(y_test, axis=1), final_predictions)
print(f"Final Ensemble Model Accuracy: {final_accuracy * 100:.2f}%")

from scipy.stats import f_oneway

# Modellerin doğruluklarını saklamak için bir liste oluşturuyoruz
# Doğrulukları doğrudan bir listeye yerleştiriyoruz (örneğin 3 model için doğruluklar)
cnn_accuracy = accuracy_score(np.argmax(y_test, axis=1), cnn_predictions)
knn_accuracy = accuracy_score(np.argmax(y_test, axis=1), knn_predictions)
rf_accuracy = accuracy_score(np.argmax(y_test, axis=1), rf_predictions)

# Bu doğrulukları liste olarak gruplayalım
accuracy_data = [cnn_accuracy, knn_accuracy, rf_accuracy]

# ANOVA testi uygulayalım
anova_stat, anova_p_val = f_oneway(cnn_accuracy, knn_accuracy, rf_accuracy)

# Sonuçları yazdıralım
print(f"ANOVA Testi - F-Statistik: {anova_stat}, P-değeri: {anova_p_val}")


# --------------------------
# 15. Eğitim ve Doğrulama Grafiklerinin Görselleştirilmesi
# --------------------------

plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('CNN Model Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('CNN Model Loss')
plt.legend()
plt.show()

# --------------------------
# 16. CNN Modelinin Kaydedilmesi
# --------------------------

model_path = 'face_expression_model2.h5'
model.save(model_path)
print(f"Model saved at {model_path}")
