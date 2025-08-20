
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt
import io
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


 


input_file = st.file_uploader("Upload you data file in csv, excel or spss sav file forms", type={".xlsx"}) # type: ignore


df = pd.read_excel(input_file)
st.success('Data Uploaded.')
# print the data
st.dataframe(df.head())


# --- Kolon seçimi ---
st.subheader("Kolon Seçimi")
target_column = st.selectbox("Hedef Kolon (Target Column)", options=["SG_L","SG_U", "SG_S", "cluster_0","cluster_1", "cluster_2", "cluster_3"], index=0)
feature_columns = st.multiselect("Özellik Kolonları (Feature Columns)", options=["upper_sum",
                                                                                 "lower_sum",
                                                                                 "trunk_sum",
                                                                                 "trunk_mmt",
                                                                                 "trunk_stability",
                                                                                 "trunk_mmt_deficit",
                                                                                 "trunk_stability_deficit",
                                                                                 "upper_deficit",
                                                                                 "lower_deficit",
                                                                                 "shooting_upper_sum",
                                                                                "shooting_lower_sum"])



# --- Model Eğitimi ---
st.subheader("Model Eğitimi")
if st.button("Modeli Eğit"):
    if target_column and feature_columns:
        X = df[feature_columns]
        y = df[target_column]

        # Modeli oluşturma ve eğitme
        model = DecisionTreeClassifier(max_depth=5, random_state=42)

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)


        # Modeli eğitim verisiyle eğitelim
        model.fit(X_train, y_train)

        print("--- Karar Ağacı Modeli Başarıyla Eğitildi ---\n")


        # --------------------------------------------------------------------------
        # 4. ADIM: MODEL PERFORMANSINI DEĞERLENDİRME
        # --------------------------------------------------------------------------
        # Test verisi üzerinde tahmin yapalım
        y_pred = model.predict(X_test)

        # Modelin doğruluğunu (accuracy) hesaplayalım
        accuracy = accuracy_score(y_test, y_pred)
        st.write(f"Modelin Test Verisi Üzerindeki Doğruluğu: {accuracy:.3f}\n")

        # Ağaç yapısını çizme
        fig, ax = plt.subplots(figsize=(12, 8))
        plot_tree(model, feature_names=feature_columns, class_names= {0: f"Not {target_column}", 1: target_column}, filled=True)
        
        # Ağaç yapısını Streamlit'te gösterme
        st.pyplot(fig)
    else:
        st.error("Lütfen hedef ve özellik kolonlarını seçin.")
