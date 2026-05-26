#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "neuralNet.hpp"
#include "webview/webview.h"

using namespace std;
using namespace neuralNet;

// ============================================================
//  Small utilities
// ============================================================

bool FileExists(const filesystem::path &filePath)
{
    ifstream file(filePath);
    return file.good();
}

string JsonEscape(const string &s)
{
    string out;
    out.reserve(s.size() + 8);

    for (char c : s)
    {
        switch (c)
        {
        case '\\':
            out += "\\\\";
            break;
        case '"':
            out += "\\\"";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            out += c;
            break;
        }
    }

    return out;
}

// webview::bind receives arguments as JSON, usually like:
// ["0.0000,0.1250,..."]
// This extracts the first string argument without needing a whole JSON library.
string ExtractFirstJsonString(const string &req)
{
    size_t start = req.find('"');
    if (start == string::npos)
        return req;

    string out;
    bool escape = false;

    for (size_t i = start + 1; i < req.size(); i++)
    {
        char c = req[i];

        if (escape)
        {
            switch (c)
            {
            case 'n':
                out += '\n';
                break;
            case 'r':
                out += '\r';
                break;
            case 't':
                out += '\t';
                break;
            case '"':
                out += '"';
                break;
            case '\\':
                out += '\\';
                break;
            default:
                out += c;
                break;
            }

            escape = false;
            continue;
        }

        if (c == '\\')
        {
            escape = true;
            continue;
        }

        if (c == '"')
            break;

        out += c;
    }

    return out;
}

vector<double> ParsePixelsCSV(const string &data)
{
    vector<double> pixels;
    pixels.reserve(784);

    stringstream ss(data);
    string value;

    while (getline(ss, value, ','))
    {
        if (value.empty())
            continue;

        double v = stod(value);

        // Allow either 0..1 or 0..255 input.
        if (v > 1.0)
            v /= 255.0;

        pixels.push_back(clamp(v, 0.0, 1.0));
    }

    return pixels;
}

vector<string> BuildLabelMap(size_t classCount)
{
    // Plain MNIST / digit-only model
    if (classCount == 10)
        return {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9"};

    // EMNIST Balanced official 47-class mapping:
    // labels are mapped using the ASCII codes from emnist-balanced-mapping.txt.
    if (classCount == 47)
    {
        return {
            "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
            "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
            "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T",
            "U", "V", "W", "X", "Y", "Z",
            "a", "b", "d", "e", "f", "g", "h", "n", "q", "r", "t"};
    }

    // Fallback for custom models.
    vector<string> labels(classCount);
    for (size_t i = 0; i < classCount; i++)
        labels[i] = to_string(i);

    return labels;
}

string BuildPredictionJson(NeuralNetwork &net, const vector<double> &inputs)
{
    vector<double> outputs = net.CalculateOutputs(inputs);

    if (outputs.empty())
        throw runtime_error("Network returned empty output.");

    vector<string> labelMap = BuildLabelMap(outputs.size());

    vector<size_t> order(outputs.size());
    for (size_t i = 0; i < order.size(); i++)
        order[i] = i;

    sort(order.begin(), order.end(),
         [&](size_t a, size_t b)
         { return outputs[a] > outputs[b]; });

    const size_t best = order[0];
    const size_t topN = min<size_t>(3, order.size());

    ostringstream json;
    json << fixed << setprecision(6);

    json << "{";
    json << "\"type\":\"prediction\",";
    json << "\"index\":" << best << ",";
    json << "\"label\":\"" << JsonEscape(labelMap[best]) << "\",";
    json << "\"confidence\":" << outputs[best] << ",";
    json << "\"top\":[";

    for (size_t rank = 0; rank < topN; rank++)
    {
        size_t i = order[rank];

        if (rank > 0)
            json << ",";

        json << "{";
        json << "\"rank\":" << (rank + 1) << ",";
        json << "\"index\":" << i << ",";
        json << "\"label\":\"" << JsonEscape(labelMap[i]) << "\",";
        json << "\"confidence\":" << outputs[i];
        json << "}";
    }

    json << "],";
    json << "\"outputs\":[";

    for (size_t i = 0; i < outputs.size(); i++)
    {
        if (i > 0)
            json << ",";

        json << "{";
        json << "\"index\":" << i << ",";
        json << "\"label\":\"" << JsonEscape(labelMap[i]) << "\",";
        json << "\"confidence\":" << outputs[i];
        json << "}";
    }

    json << "]";
    json << "}";

    return json.str();
}

filesystem::path GetAppDir(const char *argv0)
{
    try
    {
        filesystem::path exePath = filesystem::absolute(argv0);
        return exePath.parent_path();
    }
    catch (...)
    {
        return filesystem::current_path();
    }
}

filesystem::path FindFirstExisting(const vector<filesystem::path> &paths)
{
    for (const auto &p : paths)
        if (FileExists(p))
            return p;

    return {};
}

// ============================================================
//  main
// ============================================================

int main(int argc, char **argv)
{
    try
    {
        cout << "=== EMNIST/MNIST WebView Inference App ===\n";

        const filesystem::path appDir = GetAppDir(argc > 0 ? argv[0] : ".");
        const filesystem::path cwd = filesystem::current_path();

        const filesystem::path modelPath = FindFirstExisting({appDir / "emnist_model.nn",
                                                              appDir / "mnist_model.nn",
                                                              cwd / "emnist_model.nn",
                                                              cwd / "mnist_model.nn"});

        if (modelPath.empty())
        {
            cerr << "ERROR: No model found.\n";
            cerr << "Put emnist_model.nn or mnist_model.nn beside the exe.\n";
            return 1;
        }

        NeuralNetwork net(
            {784, 256, 128, 10},
            {ActivationType::ReLU,
             ActivationType::ReLU,
             ActivationType::Softmax},
            LossType::CrossEntropy,
            {1e-4, 1e-4, 0.0},
            {0.2, 0.2, 0.0});

        cout << "Loading model: " << modelPath << "\n";
        net.LoadModel(modelPath.string());
        cout << "Model loaded.\n";

        const filesystem::path uiPath = FindFirstExisting({appDir / "ui" / "index.html",
                                                           appDir / "index.html",
                                                           cwd / "ui" / "index.html",
                                                           cwd / "index.html"});

        if (uiPath.empty())
        {
            cerr << "ERROR: UI file not found.\n";
            cerr << "Expected ui/index.html or index.html beside the exe.\n";
            return 1;
        }

        string uiUrl = "file:///" + filesystem::absolute(uiPath).generic_string();

        webview::webview w(false, nullptr);
        w.set_title("EMNIST Drawer");
        w.set_size(980, 560, WEBVIEW_HINT_NONE);

        w.bind("predictPixels", [&](const string &req) -> string
               {
            try
            {
                const string csv = ExtractFirstJsonString(req);
                vector<double> pixels = ParsePixelsCSV(csv);

                if (pixels.size() != 784)
                {
                    return "{\"type\":\"error\",\"message\":\"Expected 784 pixels, got "
                        + to_string(pixels.size()) + ".\"}";
                }

                string result = BuildPredictionJson(net, pixels);

                // Console log only the top prediction. The UI gets the full top 3.
                size_t labelPos = result.find("\"label\":\"");
                if (labelPos != string::npos)
                    cout << "Predicted -> " << result.substr(labelPos, 24) << "\n";

                return result;
            }
            catch (const exception& e)
            {
                return string("{\"type\":\"error\",\"message\":\"")
                    + JsonEscape(e.what()) + "\"}";
            } });

        w.navigate(uiUrl);
        w.run();

        return 0;
    }
    catch (const exception &e)
    {
        cerr << "Fatal error: " << e.what() << "\n";
        return 1;
    }
}
