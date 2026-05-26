#pragma once
#include <vector>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <fstream>
#include <stdexcept>
#include <string>
#include <algorithm>
#include <random>
#include <functional>
#include <thread>
#include <numeric>

namespace neuralNet
{
    using std::vector;

    
    //  Enumerations
    enum class ActivationType
    {
        ReLU,
        Sigmoid,
        Tanh,
        Linear,
        Softmax
    };

    enum class LossType
    {
        MeanSquaredError,
        CrossEntropy
    };

    
    //  Activation function and derivative encapsulation
    class Activation
    {
    public:
        ActivationType type;

        Activation(ActivationType type = ActivationType::ReLU)
            : type(type) {}

        double Function(double x) const
        {
            switch (type)
            {
            case ActivationType::ReLU:    return std::max(0.0, x);
            case ActivationType::Sigmoid: return 1.0 / (1.0 + std::exp(-x));
            case ActivationType::Tanh:    return std::tanh(x);
            case ActivationType::Linear:  return x;
            case ActivationType::Softmax: return x; // handled at Layer level
            }
            return x;
        }

        double Derivative(double x) const
        {
            switch (type)
            {
            case ActivationType::ReLU:
                return x > 0 ? 1.0 : 0.0;

            case ActivationType::Sigmoid:
            {
                double s = Function(x);
                return s * (1.0 - s);
            }

            case ActivationType::Tanh:
            {
                double t = std::tanh(x);
                return 1.0 - t * t;
            }

            case ActivationType::Linear:
                return 1.0;

            case ActivationType::Softmax:
                return 1.0; // not used directly with CrossEntropy shortcut
            }
            return 1.0;
        }
    };

    
    //  Softmax helper
    inline vector<double> Softmax(const vector<double>& values)
    {
        vector<double> result(values.size());
        if (values.empty()) return result;

        double maxValue = *std::max_element(values.begin(), values.end());

        double sum = 0.0;
        for (size_t i = 0; i < values.size(); i++)
        {
            result[i] = std::exp(values[i] - maxValue);
            sum += result[i];
        }
        for (double& v : result) v /= sum;
        return result;
    }

    inline double CostDerivative(double output, double expected)
    {
        return output - expected;
    }

    
    //  Per-sample learning data
    class LayerLearnData
    {
    public:
        vector<double> inputs;
        vector<double> weightedInputs;
        vector<double> activations;
        vector<double> nodeValues;
        vector<bool>   dropoutMask;   // true = neuron kept
    };

    
    //  Layer
    class Layer
    {
    public:
        int inNodeNum;
        int outNodeNum;

        Activation activation;

        // Hyper-parameters
        double l2Lambda    = 0.0;   // L2 regularization strength
        double dropoutRate = 0.0;   // fraction of neurons to DROP (0 = off)

        // Parameters
        vector<vector<double>> weights;
        vector<double>         biases;

        // Gradients (accumulated over a batch)
        vector<vector<double>> costGradientW;
        vector<double>         costGradientB;

        // Adam first & second moment estimates
        vector<vector<double>> mW, vW;  // for weights
        vector<double>         mB, vB;  // for biases

        // Adam step counter (shared across the network; incremented externally)
        long long adamStep = 0;

        // RNG for dropout
        mutable std::mt19937 dropRng{ std::random_device{}() };

        Layer(int inNodeNum, int outNodeNum, ActivationType activationType,
              double l2Lambda = 0.0, double dropoutRate = 0.0)
            : activation(activationType),
              inNodeNum(inNodeNum),
              outNodeNum(outNodeNum),
              l2Lambda(l2Lambda),
              dropoutRate(dropoutRate)
        {
            weights      = vector<vector<double>>(outNodeNum, vector<double>(inNodeNum, 0.0));
            biases       = vector<double>(outNodeNum, 0.01);

            costGradientW = vector<vector<double>>(outNodeNum, vector<double>(inNodeNum, 0.0));
            costGradientB = vector<double>(outNodeNum, 0.0);

            // Adam moments initialised to zero
            mW = vW = vector<vector<double>>(outNodeNum, vector<double>(inNodeNum, 0.0));
            mB = vB = vector<double>(outNodeNum, 0.0);

            InitializeWeights();
        }

        // He  : N(0, sqrt(2/fan_in))  for ReLU
        // Xavier: N(0, sqrt(1/fan_in)) for everything else
        void InitializeWeights()
        {
            double stddev = (activation.type == ActivationType::ReLU)
                            ? std::sqrt(2.0 / inNodeNum)
                            : std::sqrt(1.0 / inNodeNum);

            std::mt19937 rng{ std::random_device{}() };
            std::normal_distribution<double> dist(0.0, stddev);

            for (int out = 0; out < outNodeNum; out++)
                for (int in  = 0; in  < inNodeNum;  in++)
                    weights[out][in] = dist(rng);
        }

        vector<double> CalculateWeightedInputs(const vector<double>& inputs) const
        {
            vector<double> z(outNodeNum);
            for (int out = 0; out < outNodeNum; out++)
            {
                z[out] = biases[out];
                for (int in = 0; in < inNodeNum; in++)
                    z[out] += inputs[in] * weights[out][in];
            }
            return z;
        }

        vector<double> Activate(const vector<double>& z) const
        {
            if (activation.type == ActivationType::Softmax)
                return Softmax(z);

            vector<double> out(outNodeNum);
            for (int i = 0; i < outNodeNum; i++)
                out[i] = activation.Function(z[i]);
            return out;
        }

        vector<double> CalculateOutputs(const vector<double>& inputs) const
        {
            // During inference dropout is OFF; scale activations by keep-prob
            // (inverted dropout: weights trained with /keepProb, so nothing to do
            //  because we used the inverted scaling during training below)
            return Activate(CalculateWeightedInputs(inputs));
        }

        LayerLearnData ForwardForLearning(const vector<double>& inputs)
        {
            LayerLearnData data;
            data.inputs         = inputs;
            data.weightedInputs = CalculateWeightedInputs(inputs);
            data.activations    = Activate(data.weightedInputs);
            data.nodeValues     = vector<double>(outNodeNum, 0.0);
            data.dropoutMask    = vector<bool>(outNodeNum, true);

            if (dropoutRate > 0.0 && dropoutRate < 1.0)
            {
                double keepProb = 1.0 - dropoutRate;
                std::bernoulli_distribution bernoulli(keepProb);

                for (int i = 0; i < outNodeNum; i++)
                {
                    bool keep = bernoulli(dropRng);
                    data.dropoutMask[i] = keep;
                    if (keep)
                        data.activations[i] /= keepProb;  // inverted scaling
                    else
                        data.activations[i] = 0.0;
                }
            }

            return data;
        }

        // ---- Gradient helpers ----
        void ClearGradients()
        {
            for (int out = 0; out < outNodeNum; out++)
            {
                costGradientB[out] = 0.0;
                for (int in = 0; in < inNodeNum; in++)
                    costGradientW[out][in] = 0.0;
            }
        }

        void AccumulateGradients(const LayerLearnData& data)
        {
            for (int out = 0; out < outNodeNum; out++)
            {
                double nv = data.nodeValues[out];
                costGradientB[out] += nv;
                for (int in = 0; in < inNodeNum; in++)
                    costGradientW[out][in] += data.inputs[in] * nv;
            }
        }

        void ApplyGradientsAdam(double learnRate, int batchSize,
                                double beta1 = 0.9, double beta2 = 0.999,
                                double epsilon = 1e-8)
        {
            if (batchSize <= 0) batchSize = 1;
            adamStep++;

            // Bias-correction factors
            double bc1 = 1.0 - std::pow(beta1, (double)adamStep);
            double bc2 = 1.0 - std::pow(beta2, (double)adamStep);

            for (int out = 0; out < outNodeNum; out++)
            {
                // --- Bias ---
                double gb = costGradientB[out] / batchSize;
                mB[out] = beta1 * mB[out] + (1.0 - beta1) * gb;
                vB[out] = beta2 * vB[out] + (1.0 - beta2) * gb * gb;
                double mBhat = mB[out] / bc1;
                double vBhat = vB[out] / bc2;
                biases[out] -= learnRate * mBhat / (std::sqrt(vBhat) + epsilon);

                // --- Weights ---
                for (int in = 0; in < inNodeNum; in++)
                {
                    // gradient + L2 term
                    double gw = costGradientW[out][in] / batchSize
                                + l2Lambda * weights[out][in];

                    mW[out][in] = beta1 * mW[out][in] + (1.0 - beta1) * gw;
                    vW[out][in] = beta2 * vW[out][in] + (1.0 - beta2) * gw * gw;

                    double mWhat = mW[out][in] / bc1;
                    double vWhat = vW[out][in] / bc2;

                    weights[out][in] -= learnRate * mWhat / (std::sqrt(vWhat) + epsilon);
                }
            }
        }
    };

    
    //  NeuralNetwork
    class NeuralNetwork
    {
    public:
        vector<Layer> layers;
        LossType      lossType = LossType::MeanSquaredError;

        // Adam hyper-parameters (tune as needed)
        double adamBeta1   = 0.9;
        double adamBeta2   = 0.999;
        double adamEpsilon = 1e-8;

        std::function<double(int, double)> lrScheduler =
            [](int /*epoch*/, double lr) { return lr; };

        void SetLearningRateScheduler(std::function<double(int, double)> fn)
        {
            lrScheduler = fn;
        }

        static std::function<double(int, double)> StepDecayScheduler(
            int stepSize, double decayFactor = 0.5)
        {
            return [stepSize, decayFactor](int epoch, double lr) -> double
            {
                if (epoch > 0 && epoch % stepSize == 0)
                    return lr * decayFactor;
                return lr;
            };
        }

        static std::function<double(int, double)> ExponentialDecayScheduler(double k = 0.01)
        {
            return [k](int /*epoch*/, double lr) -> double
            {
                return lr * std::exp(-k);
            };
        }

        NeuralNetwork() {}

        // layerSizes    : {input, hidden1, ..., output}
        // activations   : one per inter-layer (size = layerSizes.size()-1)
        // l2Lambdas     : L2 strength per layer (empty = all 0)
        // dropoutRates  : dropout per layer      (empty = all 0)
        NeuralNetwork(
            const vector<int>&            layerSizes,
            const vector<ActivationType>& activationTypes,
            LossType                      lossType       = LossType::MeanSquaredError,
            const vector<double>&         l2Lambdas      = {},
            const vector<double>&         dropoutRates   = {})
        {
            if (layerSizes.size() < 2)
                throw std::runtime_error("NeuralNetwork needs at least 2 layer sizes.");

            if (activationTypes.size() != layerSizes.size() - 1)
                throw std::runtime_error("Activation count must equal layerSizes.size()-1.");

            this->lossType = lossType;

            size_t numLayers = layerSizes.size() - 1;

            for (size_t i = 0; i < numLayers; i++)
            {
                double lambda  = (i < l2Lambdas.size())    ? l2Lambdas[i]    : 0.0;
                double dropout = (i < dropoutRates.size())  ? dropoutRates[i] : 0.0;

                layers.emplace_back(
                    layerSizes[i], layerSizes[i + 1],
                    activationTypes[i],
                    lambda, dropout);
            }
        }

        
        //  Inference
        vector<double> CalculateOutputs(vector<double> inputs) const
        {
            for (const Layer& layer : layers)
                inputs = layer.CalculateOutputs(inputs);
            return inputs;
        }

        int Classify(const vector<double>& inputs) const
        {
            vector<double> out = CalculateOutputs(inputs);
            return (int)(std::max_element(out.begin(), out.end()) - out.begin());
        }

        
        //  Cost
        double CostFromOutputs(const vector<double>& outputs,
                               const vector<double>& expectedOutputs) const
        {
            if (outputs.size() != expectedOutputs.size())
                throw std::runtime_error("Output and expected-output size mismatch.");

            if (lossType == LossType::CrossEntropy)
            {
                const double eps = 1e-12;
                double cost = 0.0;
                for (size_t i = 0; i < outputs.size(); i++)
                    cost += -expectedOutputs[i] * std::log(outputs[i] + eps);
                return cost;
            }

            // MSE
            double cost = 0.0;
            for (size_t i = 0; i < outputs.size(); i++)
            {
                double e = outputs[i] - expectedOutputs[i];
                cost += e * e;
            }
            return cost / (2.0 * outputs.size());
        }

        double Cost(const vector<double>& inputs,
                    const vector<double>& expectedOutputs) const
        {
            return CostFromOutputs(CalculateOutputs(inputs), expectedOutputs);
        }

        double DatasetCost(const vector<vector<double>>& inputs,
                           const vector<vector<double>>& expectedOutputs) const
        {
            if (inputs.size() != expectedOutputs.size())
                throw std::runtime_error("Dataset inputs/outputs size mismatch.");

            double total = 0.0;
            for (size_t i = 0; i < inputs.size(); i++)
                total += Cost(inputs[i], expectedOutputs[i]);
            return total / inputs.size();
        }

        // labels : integer class index per sample
        double ClassificationAccuracy(const vector<vector<double>>& inputs,
                                      const vector<int>&             labels) const
        {
            if (inputs.size() != labels.size())
                throw std::runtime_error("Inputs and labels size mismatch.");

            int correct = 0;
            for (size_t i = 0; i < inputs.size(); i++)
                if (Classify(inputs[i]) == labels[i]) correct++;

            return (double)correct / (double)inputs.size();
        }

        
        //  Backpropagation
        vector<LayerLearnData> ForwardPassForLearning(const vector<double>& inputs)
        {
            vector<LayerLearnData> learnData;
            vector<double> current = inputs;

            for (Layer& layer : layers)
            {
                LayerLearnData data = layer.ForwardForLearning(current);
                learnData.push_back(data);
                current = data.activations;
            }
            return learnData;
        }

        void CalculateOutputLayerNodeValues(
            vector<LayerLearnData>& learnData,
            const vector<double>&   expectedOutputs)
        {
            int idx = (int)layers.size() - 1;
            Layer&         outputLayer = layers[idx];
            LayerLearnData& outputData = learnData[idx];

            for (int i = 0; i < outputLayer.outNodeNum; i++)
            {
                bool softmaxCE =
                    outputLayer.activation.type == ActivationType::Softmax &&
                    lossType == LossType::CrossEntropy;

                bool sigmoidCE =
                    outputLayer.activation.type == ActivationType::Sigmoid &&
                    lossType == LossType::CrossEntropy;

                if (softmaxCE || sigmoidCE)
                {
                    outputData.nodeValues[i] =
                        outputData.activations[i] - expectedOutputs[i];
                }
                else
                {
                    double costDeriv  = CostDerivative(outputData.activations[i], expectedOutputs[i]);
                    double actDeriv   = outputLayer.activation.Derivative(outputData.weightedInputs[i]);
                    outputData.nodeValues[i] = costDeriv * actDeriv;
                }
            }
        }

        void CalculateHiddenLayerNodeValues(vector<LayerLearnData>& learnData)
        {
            for (int layerIdx = (int)layers.size() - 2; layerIdx >= 0; layerIdx--)
            {
                Layer&         curr     = layers[layerIdx];
                Layer&         next     = layers[layerIdx + 1];
                LayerLearnData& currData = learnData[layerIdx];
                LayerLearnData& nextData = learnData[layerIdx + 1];

                for (int curNode = 0; curNode < curr.outNodeNum; curNode++)
                {
                    double sum = 0.0;
                    for (int nextNode = 0; nextNode < next.outNodeNum; nextNode++)
                    {
                        // Respect dropout: skip dropped neurons from next layer
                        if (!nextData.dropoutMask[nextNode]) continue;

                        sum += next.weights[nextNode][curNode] *
                               nextData.nodeValues[nextNode];
                    }

                    double actDeriv = curr.activation.Derivative(currData.weightedInputs[curNode]);

                    // Respect dropout in current layer
                    if (!currData.dropoutMask[curNode])
                        currData.nodeValues[curNode] = 0.0;
                    else
                        currData.nodeValues[curNode] = sum * actDeriv;
                }
            }
        }

        void ClearAllGradients()
        {
            for (Layer& layer : layers)
                layer.ClearGradients();
        }

        void AddGradientsFrom(const NeuralNetwork& other)
        {
            if (layers.size() != other.layers.size())
                throw std::runtime_error("Cannot combine gradients: layer count mismatch.");

            for (size_t li = 0; li < layers.size(); li++)
            {
                Layer& dst = layers[li];
                const Layer& src = other.layers[li];

                if (dst.outNodeNum != src.outNodeNum || dst.inNodeNum != src.inNodeNum)
                    throw std::runtime_error("Cannot combine gradients: layer shape mismatch.");

                for (int out = 0; out < dst.outNodeNum; out++)
                {
                    dst.costGradientB[out] += src.costGradientB[out];
                    for (int in = 0; in < dst.inNodeNum; in++)
                        dst.costGradientW[out][in] += src.costGradientW[out][in];
                }
            }
        }

        void AccumulateAllGradients(const vector<double>& inputs,
                                    const vector<double>& expectedOutputs)
        {
            vector<LayerLearnData> learnData = ForwardPassForLearning(inputs);
            CalculateOutputLayerNodeValues(learnData, expectedOutputs);
            CalculateHiddenLayerNodeValues(learnData);

            for (size_t i = 0; i < layers.size(); i++)
                layers[i].AccumulateGradients(learnData[i]);
        }

        void ApplyAllGradientsAdam(double learnRate, int batchSize)
        {
            for (Layer& layer : layers)
                layer.ApplyGradientsAdam(learnRate, batchSize,
                                         adamBeta1, adamBeta2, adamEpsilon);
        }

        
        //  Public training API
        // Single sample (mainly for testing; prefer LearnFromDataset)
        void Learn(const vector<double>& inputs,
                   const vector<double>& expectedOutputs,
                   double learnRate)
        {
            ClearAllGradients();
            AccumulateAllGradients(inputs, expectedOutputs);
            ApplyAllGradientsAdam(learnRate, 1);
        }

        // One mini-batch
        void LearnBatch(const vector<vector<double>>& batchInputs,
                        const vector<vector<double>>& batchExpected,
                        double learnRate)
        {
            if (batchInputs.size() != batchExpected.size())
                throw std::runtime_error("Batch inputs/outputs size mismatch.");
            if (batchInputs.empty()) return;

            ClearAllGradients();
            for (size_t i = 0; i < batchInputs.size(); i++)
                AccumulateAllGradients(batchInputs[i], batchExpected[i]);

            ApplyAllGradientsAdam(learnRate, (int)batchInputs.size());
        }

        // Full training loop with epoch-level LR scheduling
        void LearnFromDataset(
            const vector<vector<double>>& inputs,
            const vector<vector<double>>& expectedOutputs,
            double  learnRate,
            int     epochs,
            int     batchSize   = 32,
            bool    shuffle     = true,
            bool    verbose     = false,
            int     threadCount = 1)
        {
            if (inputs.size() != expectedOutputs.size())
                throw std::runtime_error("Dataset inputs/outputs size mismatch.");
            if (inputs.empty()) return;
            if (batchSize <= 0) batchSize = 32;

            vector<size_t> indices(inputs.size());
            for (size_t i = 0; i < indices.size(); i++) indices[i] = i;

            std::mt19937 rng{ std::random_device{}() };
            double currentLR = learnRate;

            for (int epoch = 0; epoch < epochs; epoch++)
            {
                currentLR = lrScheduler(epoch, currentLR);

                if (shuffle)
                    std::shuffle(indices.begin(), indices.end(), rng);

                for (size_t start = 0; start < indices.size(); start += batchSize)
                {
                    const size_t remaining = indices.size() - start;
                    const int count = (int)std::min((size_t)batchSize, remaining);

                    ClearAllGradients();

                    int workersToUse = std::max(1, threadCount);
                    workersToUse = std::min(workersToUse, count);

                    if (workersToUse == 1)
                    {
                        for (int offset = 0; offset < count; offset++)
                        {
                            size_t di = indices[start + offset];
                            AccumulateAllGradients(inputs[di], expectedOutputs[di]);
                        }
                    }
                    else
                    {
                        vector<NeuralNetwork> workers;
                        workers.reserve(workersToUse);

                        std::random_device rd;

                        for (int t = 0; t < workersToUse; t++)
                        {
                            workers.push_back(*this);
                            workers.back().ClearAllGradients();

                            // Avoid identical dropout streams across worker copies.
                            for (Layer& layer : workers.back().layers)
                                layer.dropRng.seed(rd() ^ (unsigned)(t * 2654435761u));
                        }

                        vector<std::thread> threads;
                        threads.reserve(workersToUse);

                        for (int t = 0; t < workersToUse; t++)
                        {
                            int begin = (count * t) / workersToUse;
                            int end   = (count * (t + 1)) / workersToUse;

                            threads.emplace_back([&, t, begin, end]()
                            {
                                for (int offset = begin; offset < end; offset++)
                                {
                                    size_t di = indices[start + offset];
                                    workers[t].AccumulateAllGradients(inputs[di], expectedOutputs[di]);
                                }
                            });
                        }

                        for (std::thread& th : threads)
                            th.join();

                        for (const NeuralNetwork& worker : workers)
                            AddGradientsFrom(worker);
                    }

                    ApplyAllGradientsAdam(currentLR, count);
                }

                if (verbose)
                {
                    double cost = DatasetCost(inputs, expectedOutputs);
                    std::cout << "Epoch " << epoch + 1 << "/" << epochs
                              << "  LR=" << currentLR
                              << "  Cost=" << cost << "\n";
                }
            }
        }

        
        //  Save / Load  (format V3)
        void SaveModel(const std::string& filePath) const
        {
            std::ofstream file(filePath);
            if (!file.is_open())
                throw std::runtime_error("Could not open file for saving: " + filePath);

            file << "NEURAL_NET_HEADER_ONLY_V3\n";
            file << static_cast<int>(lossType) << "\n";
            file << layers.size() << "\n";

            for (const Layer& layer : layers)
            {
                file << layer.inNodeNum  << " "
                     << layer.outNodeNum << " "
                     << static_cast<int>(layer.activation.type) << " "
                     << layer.l2Lambda   << " "
                     << layer.dropoutRate << "\n";

                for (int out = 0; out < layer.outNodeNum; out++)
                    file << layer.biases[out] << " ";
                file << "\n";

                for (int out = 0; out < layer.outNodeNum; out++)
                {
                    for (int in = 0; in < layer.inNodeNum; in++)
                        file << layer.weights[out][in] << " ";
                    file << "\n";
                }

                // Save Adam moments so training can be resumed
                for (int out = 0; out < layer.outNodeNum; out++)
                    file << layer.mB[out] << " ";
                file << "\n";

                for (int out = 0; out < layer.outNodeNum; out++)
                    file << layer.vB[out] << " ";
                file << "\n";

                for (int out = 0; out < layer.outNodeNum; out++)
                {
                    for (int in = 0; in < layer.inNodeNum; in++)
                        file << layer.mW[out][in] << " ";
                    file << "\n";
                }

                for (int out = 0; out < layer.outNodeNum; out++)
                {
                    for (int in = 0; in < layer.inNodeNum; in++)
                        file << layer.vW[out][in] << " ";
                    file << "\n";
                }

                file << layer.adamStep << "\n";
            }
        }

        void LoadModel(const std::string& filePath)
        {
            std::ifstream file(filePath);
            if (!file.is_open())
                throw std::runtime_error("Could not open file for loading: " + filePath);

            std::string header;
            file >> header;

            if (header != "NEURAL_NET_HEADER_ONLY_V3")
                throw std::runtime_error(
                    "Invalid model file (expected V3). "
                    "V2 models are not forward-compatible.");

            int lossValue;
            file >> lossValue;
            lossType = static_cast<LossType>(lossValue);

            size_t layerCount;
            file >> layerCount;
            layers.clear();

            for (size_t i = 0; i < layerCount; i++)
            {
                int    inN, outN, actVal;
                double lambda, dropout;
                file >> inN >> outN >> actVal >> lambda >> dropout;

                Layer layer(inN, outN, static_cast<ActivationType>(actVal), lambda, dropout);

                for (int out = 0; out < outN; out++)
                    file >> layer.biases[out];

                for (int out = 0; out < outN; out++)
                    for (int in = 0; in < inN; in++)
                        file >> layer.weights[out][in];

                for (int out = 0; out < outN; out++) file >> layer.mB[out];
                for (int out = 0; out < outN; out++) file >> layer.vB[out];

                for (int out = 0; out < outN; out++)
                    for (int in = 0; in < inN; in++)
                        file >> layer.mW[out][in];

                for (int out = 0; out < outN; out++)
                    for (int in = 0; in < inN; in++)
                        file >> layer.vW[out][in];

                file >> layer.adamStep;

                layers.push_back(layer);
            }
        }
    };

}