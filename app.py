import seaborn as sns
import matplotlib.pyplot as plt

df = sns.load_dataset('titanic')
df.head()
df.info()
df.isnull().sum()
df_clean = df.dropna(subset=['age', 'embarked'])

plt.figure(figsize=(8, 5))
sns.countplot(data=df_clean, x='class', hue='survived')
plt.title('Survival Count by Passenger Class')

plt.figure(figsize=(8, 5))
sns.histplot(data=df_clean, x='age', hue='survived', bins=30, kde=True)
plt.title('Age Distribution: Survivors vs Non-Survivors')

survival_by_gender = df_clean.groupby('sex')['survived'].mean() * 100
survival_by_gender

plt.figure(figsize=(8, 5))
sns.barplot(x=survival_by_gender.index, y=survival_by_gender.values)
plt.title('Survival Rate by Gender (%)')
plt.ylabel('Survival Rate (%)')

avg_fare_by_class = df_clean.groupby('class')['fare'].mean()
avg_fare_by_class

plt.figure(figsize=(8, 5))
avg_fare_by_class.plot(kind='bar', color=['#F18F01', '#C73E1D', '#6A994E'])
plt.title('Average Fare Paid by Class')
plt.ylabel('Average Fare ($)')

