# WEKA Decision Support System

C# ve WEKA ile geliştirilen masaüstü karar destek sistemi. Hedef, kullanıcının
seçtiği ARFF veri setinde sınıflandırıcıları karşılaştırmak, en iyi modelin
doğru sınıflandırdığı kayıt sayısını göstermek ve yeni kayıt için tahmin üretmek.

## Başlangıç örneği

`samples/WekaConsole` klasöründe dersle birlikte verilen konsol örneğinin
`Program.cs` ve `ConsoleApplication1.csproj` dosyaları yer alır.

Proje dosyası .NET Framework 4.0 Client Profile ve x86 hedefliyor. Derleme
için proje dosyasında belirtilen WEKA ve IKVM DLL'leri ile
`Properties/AssemblyInfo.cs` gerekiyor. Bu dosyalar teslim edilen örnek
dosyalar arasında bulunmadığından örneğin derlemesi doğrulanmadı.
