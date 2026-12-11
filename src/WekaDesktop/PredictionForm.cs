using System;
using System.Globalization;
using System.Windows.Forms;
using weka.classifiers;
using weka.core;

namespace WekaDesktop;

internal sealed record PredictionModel(string Name, Classifier Model, Instances Header);

internal sealed class PredictionForm : Form
{
    private readonly PredictionModel winner;
    private readonly Control[] inputs;

    public PredictionForm(PredictionModel winner)
    {
        this.winner = winner;
        Text = $"Yeni kayıt • {winner.Name}";
        Width = 560;
        Height = 420;
        StartPosition = FormStartPosition.CenterParent;
        var fields = new TableLayoutPanel
        {
            Dock = DockStyle.Fill, AutoScroll = true, ColumnCount = 2,
            Padding = new Padding(12)
        };
        var submit = new Button { Text = "Tahmin et", Dock = DockStyle.Bottom, Height = 36 };
        Controls.Add(fields);
        Controls.Add(submit);
        inputs = new Control[winner.Header.classIndex()];
        for (int i = 0; i < inputs.Length; i++)
        {
            var attribute = winner.Header.attribute(i);
            Control input;
            if (attribute.isNominal())
            {
                var list = new ComboBox { DropDownStyle = ComboBoxStyle.DropDownList };
                for (int j = 0; j < attribute.numValues(); j++) list.Items.Add(attribute.value(j));
                input = list;
            }
            else
            {
                input = new TextBox();
                if (!attribute.isNumeric() || attribute.isDate())
                {
                    input.Text = "Desteklenmeyen girdi türü";
                    input.Enabled = submit.Enabled = false;
                }
            }
            input.Width = 210;
            inputs[i] = input;
            fields.Controls.Add(new Label { Text = attribute.name(), AutoSize = true }, 0, i);
            fields.Controls.Add(input, 1, i);
        }
        submit.Click += Predict;
    }

    private void Predict(object sender, EventArgs args)
    {
        try
        {
            var header = winner.Header;
            var row = new DenseInstance(header.numAttributes());
            row.setDataset(header);
            for (int i = 0; i < inputs.Length; i++)
            {
                if (inputs[i] is ComboBox list && list.SelectedIndex >= 0)
                    row.setValue(i, (double)list.SelectedIndex);
                else if (inputs[i] is TextBox box && TryNumber(box.Text, out double value))
                    row.setValue(i, value);
                else
                {
                    inputs[i].Focus();
                    MessageBox.Show(this, $"{header.attribute(i).name()} için geçerli bir değer girin.");
                    return;
                }
            }
            row.setClassMissing();
            double prediction = winner.Model.classifyInstance(row);
            string label = double.IsNaN(prediction) ? "Sınıf belirlenemedi" : header.classAttribute().value((int)prediction);
            MessageBox.Show(this, $"{header.classAttribute().name()}: {label}", winner.Name);
        }
        catch (Exception error) { MessageBox.Show(this, error.Message, "Tahmin hatası"); }
    }

    private static bool TryNumber(string text, out double value)
    {
        bool parsed = double.TryParse(text, NumberStyles.Float, CultureInfo.CurrentCulture, out value)
            || double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out value);
        return parsed && double.IsFinite(value);
    }
}
