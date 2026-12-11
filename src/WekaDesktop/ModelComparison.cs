using System;
using System.Collections.Generic;
using System.Linq;
using weka.classifiers;
using weka.classifiers.bayes;
using weka.classifiers.functions;
using weka.classifiers.lazy;
using weka.classifiers.meta;
using weka.classifiers.trees;
using weka.core;
using weka.filters;
using weka.filters.unsupervised.attribute;

namespace WekaDesktop;

internal static class ModelComparison
{
    private static FilteredClassifier Pipeline(Classifier model, Filter filter)
    {
        var classifier = new FilteredClassifier();
        classifier.setClassifier(model);
        classifier.setFilter(filter);
        return classifier;
    }

    private static Classifier Numeric(Classifier model)
    {
        var filters = new MultiFilter();
        filters.setFilters(new Filter[] { new NominalToBinary(), new Normalize() });
        return Pipeline(model, filters);
    }

    internal static (string Report, PredictionModel Winner) Run(Instances original)
    {
        var data = new Instances(original);
        if (data.numAttributes() < 2)
            throw new InvalidOperationException("En az bir girdi ve bir hedef sütunu gerekiyor.");
        data.setClassIndex(data.numAttributes() - 1);
        if (!data.classAttribute().isNominal())
            throw new InvalidOperationException("Son sütun nominal bir sınıf olmalı.");
        data.deleteWithMissingClass();
        int total = data.numInstances();
        int trainSize = (int)Math.Round(total * 0.66, MidpointRounding.AwayFromZero);
        if (trainSize < 2 || trainSize >= total)
            throw new InvalidOperationException("Eğitim ve test için yeterli etiketli kayıt yok.");
        data.randomize(new java.util.Random(42));
        var train = new Instances(data, 0, trainSize);
        var test = new Instances(data, trainSize, total - trainSize);
        if (!Enumerable.Range(0, trainSize).Select(i => train.instance(i).classValue()).Distinct().Skip(1).Any())
            throw new InvalidOperationException("Eğitim bölümünde en az iki sınıf bulunmalı.");
        var approaches = new List<(string Name, Func<Classifier> Create)>();
        foreach (int k in new[] { 1, 3, 5, 7, 9 })
            if (k <= trainSize)
                approaches.Add(($"KNN (k={k})", () => Numeric(new IBk(k))));
        approaches.Add(("Naive Bayes", () => Pipeline(new NaiveBayes(), new Discretize())));
        approaches.Add(("Logistic", () => Numeric(new Logistic())));
        approaches.Add(("J48", () => new J48()));
        approaches.Add(("Random Tree", () => new RandomTree()));
        approaches.Add(("Random Forest", () => new RandomForest()));
        approaches.Add(("MLP", () => Numeric(new MultilayerPerceptron())));
        approaches.Add(("SVM", () => Numeric(new SMO())));

        var scores = new List<(string Name, int Correct)>();
        var errors = new List<string>();
        foreach (var approach in approaches)
        {
            try
            {
                int correct = 0;
                var model = approach.Create();
                model.buildClassifier(train);
                for (int i = 0; i < test.numInstances(); i++)
                {
                    var originalRow = test.instance(i);
                    var row = new DenseInstance(originalRow);
                    row.setDataset(test);
                    row.setClassMissing();
                    if (model.classifyInstance(row) == originalRow.classValue()) correct++;
                }
                scores.Add((approach.Name, correct));
            }
            catch (TypeInitializationException error)
{
    var log = System.IO.Path.GetTempFileName();
    System.IO.File.WriteAllText(log, error.ToString());
    throw new InvalidOperationException(
        $"WEKA başlatılamadı. Ayrıntılar: {log}", error);
}
catch (Exception error)
{
    errors.Add($"{approach.Name}: {error.Message}");
}
        }
        var lines = new List<string> { $"Eğitim: {trainSize} kayıt • Test: {test.numInstances()} kayıt" };
        PredictionModel winner = null;
        if (scores.Count > 0)
        {
            int best = scores.Max(s => s.Correct);
            lines.Add("En yüksek skor: " + string.Join(", ", scores.Where(s => s.Correct == best).Select(s => s.Name)));
            var name = scores.First(s => s.Correct == best).Name;
            var model = approaches.First(a => a.Name == name).Create();
            model.buildClassifier(train);
            winner = new PredictionModel(name, model, new Instances(data, 0));
            lines.Add($"Tahmin modeli: {name} ({trainSize} kayıtla eğitildi)");
            foreach (var s in scores.OrderByDescending(s => s.Correct))
                lines.Add($"{s.Name}: {s.Correct} / {test.numInstances()} doğru");
        }
        if (approaches.Count < 12) lines.Add("Eğitim kümesinden büyük k değerleri atlandı.");
        lines.AddRange(errors);
        return (string.Join(System.Environment.NewLine, lines), winner);
    }
}
