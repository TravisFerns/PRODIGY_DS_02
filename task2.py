import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("titanic_data.csv")

print(df.shape)
print(df.isnull().sum())
print(df.describe())

#cleaning data 
df = df.drop(columns=['Cabin'])  # too many missing, drop it
df['Age'] = df['Age'].fillna(df['Age'].median()) #fill missing age with median
df.dropna() # drop remaining nulls (2 embarked rows)

print("After cleaning the data:", df.shape)
print("survival Rate:", round(df['Survived'].mean() *100,1 ), "%")

# Survival by gender
gender_surv = df.groupby('Sex')['Survived'].mean() * 100
print(gender_surv)

plt.figure(figsize=(12,6))
plt.title("Survival by gender")
plt.bar(gender_surv.index, gender_surv.values, color='steelblue')
plt.xlabel("Gender")
plt.ylabel("Survival Rate %")
plt.tight_layout()
plt.savefig('survival_by_gender.png', dpi=150)
plt.show()

#Survival by Class
class_surv = df.groupby('Pclass')['Survived']. mean()*100
print(class_surv)

plt.figure(figsize=(12,6))
plt.title("Survival by class")
plt.bar(class_surv.index, class_surv.values, color='steelblue')
plt.xlabel("Class")
plt.ylabel("Survival Rate %")
plt.xticks([1, 2, 3], ['1st Class', '2nd Class', '3rd Class'])
plt.tight_layout()
plt.savefig('survival_by_class.png', dpi=150)
plt.show()

#Age dist of Survivors vs Non-Survivors 
surv_age = df[df['Survived'] == 1]['Age']
died_age = df[df['Survived'] == 0]['Age']

plt.figure(figsize=(12,6))
plt.title("Age Distribution - Survivors vs Non-Survivors")
plt.hist(surv_age, color='steelblue', alpha=0.6, label='Survived')
plt.hist(died_age, color='red', alpha=0.6, label='Died')
plt.xlabel('Age')
plt.ylabel('Number of Passengers')
plt.legend()
plt.tight_layout()
plt.savefig('age_distribution.png', dpi=150)
plt.show()