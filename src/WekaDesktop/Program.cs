using System;
using System.Drawing;
using System.IO;
using System.Threading.Tasks;
using System.Windows.Forms;
using weka.core;

namespace WekaDesktop;

internal static class Program
{
    [STAThread]
    private static void Main()
    {   
        java.lang.System.setProperty("com.github.fommil.netlib.ARPACK",
        "com.github.fommil.netlib.F2jARPACK");

        ApplicationConfiguration.Initialize();
        Application.Run(new DatasetForm());
    }
}

internal sealed class DatasetForm : Form
{
    private readonly Label summary = new() { AutoSize = true, Text = "Bir ARFF dosyası seçin.", Margin = new Padding(12, 9, 3, 3) };
    private readonly Button browse = new() { Text = "Gözat…", AutoSize = true };
    private readonly DataGridView columns = new()
    {
        Dock = DockStyle.Fill,
        ReadOnly = true,
        AllowUserToAddRows = false,
        AllowUserToDeleteRows = false,
        RowHeadersVisible = false,
        AutoSizeColumnsMode = DataGridViewAutoSizeColumnsMode.Fill
    };

    private Instances dataset;
    private PredictionModel winner;
    private readonly Button predict = new() { Text = "Yeni kayıt", AutoSize = true, Enabled = false };
    private readonly Button compare = new() { Text = "Modelleri karşılaştır", Enabled = false, AutoSize = true };

    private async void Compare(object sender, EventArgs args)
    {
        predict.Enabled = compare.Enabled = browse.Enabled = false;
        UseWaitCursor = true;
        try
        {
            var result = await Task.Run(() => ModelComparison.Run(dataset));
            if (IsDisposed) return;
            winner = result.Winner;
            MessageBox.Show(this, result.Report, "İki katlı çapraz doğrulama");
        }
        catch (Exception error)
        {
            if (!IsDisposed) MessageBox.Show(this, error.Message, "Karşılaştırma");
        }
        finally
        {
            if (!IsDisposed)
            {
                compare.Enabled = browse.Enabled = true;
                predict.Enabled = winner != null;
                UseWaitCursor = false;
            }
        }
    }

    public DatasetForm()
    {
        Text = "WEKA • Veri seti";
        ClientSize = new Size(760, 440);
        Padding = new Padding(12);
        var toolbar = new FlowLayoutPanel { Dock = DockStyle.Top, AutoSize = true };
        toolbar.Controls.Add(browse);
        toolbar.Controls.Add(compare);
        compare.Click += Compare;
        toolbar.Controls.Add(predict);
        predict.Click += (_, _) =>
        {
            using var form = new PredictionForm(winner);
            form.ShowDialog(this);
        };
        toolbar.Controls.Add(summary);
        columns.Columns.Add("attribute", "Sütun adı");
        columns.Columns.Add("type", "Veri türü");
        columns.Columns.Add("role", "Rol");
        Controls.Add(columns);
        Controls.Add(toolbar);
        browse.Click += OpenDataset;
    }

    private async void OpenDataset(object sender, EventArgs args)
    {
        using var dialog = new OpenFileDialog { Filter = "WEKA veri seti (*.arff)|*.arff" };
        if (dialog.ShowDialog(this) != DialogResult.OK) return;

        predict.Enabled = compare.Enabled = browse.Enabled = false;
        UseWaitCursor = true;
        try
        {
            string path = dialog.FileName;
            var data = await Task.Run(() => ReadDataset(path));
            if (IsDisposed) return;
            winner = null;
            dataset = data;
            columns.Rows.Clear();
            for (int i = 0; i < data.numAttributes(); i++)
            {
                var attribute = data.attribute(i);
                columns.Rows.Add(attribute.name(), weka.core.Attribute.typeToString(attribute),
                    i == data.numAttributes() - 1 ? "Hedef sınıf (son sütun)" : "Girdi");
            }
            summary.Text = $"{Path.GetFileName(path)}  •  {data.numInstances()} kayıt  •  {data.numAttributes()} sütun";
        }
        catch (Exception error)
        {
            if (!IsDisposed) MessageBox.Show(this, error.Message, "Veri seti açılamadı");
        }
        finally
        {
            if (!IsDisposed)
            {
                compare.Enabled = dataset != null;
                browse.Enabled = true;
                predict.Enabled = winner != null;
                UseWaitCursor = false;
            }
        }
    }

    private static Instances ReadDataset(string path)
    {
        var reader = new java.io.BufferedReader(new java.io.InputStreamReader(
            new java.io.FileInputStream(path), "UTF-8"));
        try { return new Instances(reader); }
        finally { reader.close(); }
    }
}
