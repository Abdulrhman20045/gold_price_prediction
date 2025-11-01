import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# تحميل البيانات
data = pd.read_csv("gld_price_data.csv")  # ضع هنا المسار الصحيح للملف

# عرض أول 5 صفوف من البيانات
print(data.head())

# تحديد المتغيرات المستقلة والمتغير التابع
X = data[['Date']]  # عمود التاريخ
y = data['EUR/USD']  # عمود السعر

# تحويل التاريخ إلى أرقام لتسهيل الانحدار
X['Date'] = pd.to_datetime(X['Date']).map(pd.Timestamp.toordinal)

# تقسيم البيانات إلى تدريب واختبار
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# بناء نموذج الانحدار الخطي
model = LinearRegression()
model.fit(X_train, y_train)

# التنبؤ باستخدام مجموعة الاختبار
y_pred = model.predict(X_test)

# تقييم النموذج
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error: {mse}")
print(f"R^2 Score: {r2}")

# رسم النتائج
plt.figure(figsize=(10, 5))
plt.plot(X_test, y_test, 'b.', label='Actual Prices')
plt.plot(X_test, y_pred, 'r-', label='Predicted Prices')
plt.xlabel('Date')
plt.ylabel('Gold Price (EUR/USD)')
plt.title('Actual vs Predicted Gold Prices')
plt.legend()
plt.show()
