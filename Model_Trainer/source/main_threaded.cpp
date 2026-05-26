#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "neuralNet.hpp"

using namespace std;
using namespace neuralNet;

constexpr int IMAGE_SIZE = 784;
constexpr int CLASS_COUNT = 47;

struct EMNISTDataset
{
    vector<vector<double>> inputs;
    vector<vector<double>> expectedOutputs;
    vector<int> labels;
};

bool FileExists(const string& filePath)
{
    ifstream file(filePath);
    return file.good();
}

vector<double> FixEMNISTImage(const vector<double>& input)
{
    vector<double> output(IMAGE_SIZE);

    for (int y = 0; y < 28; y++)
    {
        for (int x = 0; x < 28; x++)
        {
            output[y * 28 + x] = input[x * 28 + (27 - y)];
        }
    }

    return output;
}

vector<double> ShiftImage(const vector<double>& input, int shiftX, int shiftY)
{
    vector<double> output(IMAGE_SIZE, 0.0);

    for (int y = 0; y < 28; y++)
    {
        for (int x = 0; x < 28; x++)
        {
            int newX = x + shiftX;
            int newY = y + shiftY;

            if (newX >= 0 && newX < 28 && newY >= 0 && newY < 28)
                output[newY * 28 + newX] = input[y * 28 + x];
        }
    }

    return output;
}

vector<double> AddNoise(const vector<double>& input, double amount)
{
    static mt19937 rng{ random_device{}() };
    uniform_real_distribution<double> dist(-amount, amount);

    vector<double> output = input;

    for (double& pixel : output)
        pixel = clamp(pixel + dist(rng), 0.0, 1.0);

    return output;
}

vector<double> RandomAugment(const vector<double>& input)
{
    static mt19937 rng{ random_device{}() };

    uniform_int_distribution<int> shiftDist(-1, 1);
    bernoulli_distribution noiseChance(0.5);

    vector<double> output = ShiftImage(input, shiftDist(rng), shiftDist(rng));

    if (noiseChance(rng))
        output = AddNoise(output, 0.025);

    return output;
}

bool ParseEMNISTRow(const string& line, vector<double>& inputs, vector<double>& expected, int& label)
{
    if (line.empty())
        return false;

    stringstream ss(line);
    string value;

    if (!getline(ss, value, ','))
        return false;

    try
    {
        label = stoi(value);
    }
    catch (...)
    {
        return false; // header row
    }

    if (label < 0 || label >= CLASS_COUNT)
        throw runtime_error("Label out of range: " + to_string(label));

    inputs.assign(IMAGE_SIZE, 0.0);
    expected.assign(CLASS_COUNT, 0.0);
    expected[label] = 1.0;

    for (int i = 0; i < IMAGE_SIZE; i++)
    {
        if (!getline(ss, value, ','))
            throw runtime_error("Bad CSV row: expected 784 pixels.");

        double pixel = stod(value);
        if (pixel > 1.0)
            pixel /= 255.0;

        inputs[i] = clamp(pixel, 0.0, 1.0);
    }

    inputs = FixEMNISTImage(inputs);
    return true;
}

EMNISTDataset LoadEMNISTCSV(const string& filename, bool augment)
{
    EMNISTDataset ds;

    ifstream file(filename);
    if (!file.is_open())
    {
        cout << "Error: Could not open file: " << filename << "\n";
        return ds;
    }

    string line;
    while (getline(file, line))
    {
        vector<double> inputs;
        vector<double> expected;
        int label = -1;

        if (!ParseEMNISTRow(line, inputs, expected, label))
            continue;

        ds.inputs.push_back(inputs);
        ds.expectedOutputs.push_back(expected);
        ds.labels.push_back(label);

        if (augment)
        {
            ds.inputs.push_back(RandomAugment(inputs));
            ds.expectedOutputs.push_back(expected);
            ds.labels.push_back(label);
        }
    }

    return ds;
}

bool TrainEMNIST(
    NeuralNetwork& net,
    const string& filename,
    int epochs,
    double learnRate,
    int batchSize,
    bool augment,
    int lrStepSize,
    double lrDecayFactor,
    int threadCount)
{
    cout << "Loading training data: " << filename << "\n";

    EMNISTDataset ds = LoadEMNISTCSV(filename, augment);

    if (ds.inputs.empty())
    {
        cout << "No training data loaded. Training aborted.\n";
        return false;
    }

    cout << "Loaded " << ds.inputs.size() << " samples";
    if (augment)
        cout << " with augmentation";
    cout << "\n";

    if (lrStepSize > 0)
    {
        net.SetLearningRateScheduler(
            NeuralNetwork::StepDecayScheduler(lrStepSize, lrDecayFactor));

        cout << "LR decay: factor " << lrDecayFactor
             << " every " << lrStepSize << " epochs\n";
    }

    cout << "Threads: " << threadCount << "\n";

    net.LearnFromDataset(
        ds.inputs,
        ds.expectedOutputs,
        learnRate,
        epochs,
        batchSize,
        true,
        true,
        threadCount);

    return true;
}

void TestEMNIST(NeuralNetwork& net, const string& filename)
{
    cout << "\nTesting data: " << filename << "\n";

    EMNISTDataset ds = LoadEMNISTCSV(filename, false);

    if (ds.inputs.empty())
    {
        cout << "No test data loaded.\n";
        return;
    }

    double acc = net.ClassificationAccuracy(ds.inputs, ds.labels);
    int correct = (int)round(acc * ds.inputs.size());

    cout << "Correct: " << correct << " / " << ds.inputs.size() << "\n";
    cout << fixed << setprecision(2)
         << "Accuracy: " << acc * 100.0 << "%\n";
}

int main()
{
    const string dataDir = filesystem::current_path().string() + "\\";

    const string trainCsv  = dataDir + "emnist_train.csv";
    const string testCsv   = dataDir + "emnist_test.csv";
    const string modelPath = dataDir + "emnist_model.nn";

    const double learnRate = 0.01;
    const int epochs = 25;
    const int batchSize = 64;
    const bool augment = true;
    const int lrStepSize = 8;
    const double lrDecayFactor = 0.5;

    unsigned hw = thread::hardware_concurrency();
    const int threadCount = (hw == 0) ? 4 : max(1u, hw - 1);

    cout << "=== EMNIST Balanced Neural Network ===\n";
    cout << "Current path: " << filesystem::current_path() << "\n";
    cout << "Model path: " << modelPath << "\n\n";

    NeuralNetwork net(
        { 784, 512, 256, 47 },
        {
            ActivationType::ReLU,
            ActivationType::ReLU,
            ActivationType::Softmax
        },
        LossType::CrossEntropy,
        { 1e-4, 1e-4, 0.0 },
        { 0.2,  0.2,  0.0 }
    );

    if (FileExists(modelPath))
    {
        cout << "Found saved model. Loading...\n";
        net.LoadModel(modelPath);
        cout << "Model loaded.\n";
    }
    else
    {
        bool trained = TrainEMNIST(
            net,
            trainCsv,
            epochs,
            learnRate,
            batchSize,
            augment,
            lrStepSize,
            lrDecayFactor,
            threadCount);

        if (!trained)
            return 1;

        cout << "Saving model: " << modelPath << "\n";
        net.SaveModel(modelPath);
    }

    if (FileExists(testCsv))
        TestEMNIST(net, testCsv);
    else
        cout << "\nTest CSV not found: " << testCsv << "\n";

    return 0;
}
