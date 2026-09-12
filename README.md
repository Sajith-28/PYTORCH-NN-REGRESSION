# EXP 01 : Developing a Neural Network Regression Model using PyTorch

## Aim

To develop a simple neural network regression model using PyTorch and train the model to learn the relationship between input and output values.

## Algorithm

1. Import the required libraries such as PyTorch, NumPy and Matplotlib.
2. Create the input values `X` using `torch.linspace()`.
3. Generate random noise and add it to the output values.
4. Create the output using the equation `y = 2X + 1 + noise`.
5. Plot the generated data using a scatter plot.
6. Create a neural network model using `nn.Linear`.
7. Initialize the model with one input feature and one output feature.
8. Define Mean Squared Error (MSE) as the loss function.
9. Use Stochastic Gradient Descent (SGD) as the optimizer.
10. Train the model for 50 epochs.
11. In each epoch, calculate the prediction and loss.
12. Perform backpropagation and update the model parameters.
13. Store the loss values and plot the loss against the number of epochs.
14. Use the final weight and bias to calculate the predicted output.

## Program

```python
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

%matplotlib inline


# Creating input data
X = torch.linspace(1, 50, 50).reshape(-1, 1)


# Generating random noise
torch.manual_seed(71)
e = torch.randint(-8, 9, (50, 1), dtype=torch.float)


# Creating output data
y = 2 * X + 1 + e


# Plotting the data
plt.scatter(X, y)
plt.ylabel('y')
plt.xlabel('x')


# Creating the model
class Model(nn.Module):

    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        y_pred = self.linear(x)
        return y_pred


# Creating the model
torch.manual_seed(59)
model = Model(1, 1)


# Loss function and optimizer
criterion = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.001)


# Training the model
epochs = 50
losses = []

for i in range(epochs):

    i = i + 1

    # Forward pass
    y_pred = model.forward(X)

    # Calculating loss
    loss = criterion(y_pred, y)

    # Storing loss
    losses.append(loss.item())

    print(
        f'epoch: {i} '
        f'loss: {loss.item()} '
        f'weight: {model.linear.weight.item()} '
        f'bias: {model.linear.bias.item()}'
    )

    # Clearing gradients
    optimizer.zero_grad()

    # Backpropagation
    loss.backward()

    # Updating model parameters
    optimizer.step()


# Plotting the loss
plt.plot(range(epochs), losses)

plt.ylabel('MSE Loss')
plt.xlabel('Epoch')

plt.show()


# Getting the trained weight and bias
x = np.linspace(0.0, 50.0, 50)

current_weight = model.linear.weight.item()
current_bias = model.linear.bias.item()

predicted_y = current_weight * x + current_bias


# Plotting the predicted output
plt.plot(x, predicted_y)

plt.xlabel('x')
plt.ylabel('Predicted y')

plt.show()
```

## Output

The program produces:

### 1. Scatter Plot

<img width="953" height="573" alt="image" src="https://github.com/user-attachments/assets/1ea5b7ee-bc9c-471a-bfe1-98641a74ab4b" />

### 2. Training Output

The program displays the epoch number, loss, weight and bias values during training.

For example:

```text
epoch: 1  loss: 3057.216796875  weight: 0.10597813129425049 bias: 0.9637961387634277
epoch: 2  loss: 1588.5311279296875  weight: 3.334900379180908 bias: 1.0604636669158936
epoch: 3  loss: 830.2999877929688  weight: 1.0148327350616455 bias: 0.9922628402709961
epoch: 4  loss: 438.8524169921875  weight: 2.6817996501922607 bias: 1.0425218343734741
epoch: 5  loss: 236.7615203857422  weight: 1.4840211868286133 bias: 1.0076650381088257
epoch: 6  loss: 132.4291229248047  weight: 2.3446059226989746 bias: 1.0339646339416504
epoch: 7  loss: 78.56572723388672  weight: 1.7262253761291504 bias: 1.0163217782974243
epoch: 8  loss: 50.75775909423828  weight: 2.170504093170166 bias: 1.0302516222000122
epoch: 9  loss: 36.4012336730957  weight: 1.8512457609176636 bias: 1.0214954614639282
epoch: 10  loss: 28.989229202270508  weight: 2.0806007385253906 bias: 1.029038906097412
epoch: 11  loss: 25.162382125854492  weight: 1.9157683849334717 bias: 1.0248701572418213
epoch: 12  loss: 23.186473846435547  weight: 2.034165620803833 bias: 1.0291162729263306
epoch: 13  loss: 22.166126251220703  weight: 1.9490584135055542 bias: 1.027315616607666
epoch: 14  loss: 21.639110565185547  weight: 2.010172128677368 bias: 1.0298590660095215
epoch: 15  loss: 21.366771697998047  weight: 1.9662237167358398 bias: 1.0292805433273315
epoch: 16  loss: 21.22591781616211  weight: 1.997764229774475 bias: 1.030944585800171
epoch: 17  loss: 21.15294647216797  weight: 1.9750648736953735 bias: 1.0309966802597046
epoch: 18  loss: 21.115009307861328  weight: 1.991337537765503 bias: 1.032206416130066
epoch: 19  loss: 21.095176696777344  weight: 1.9796085357666016 bias: 1.0325838327407837
epoch: 20  loss: 21.084684371948242  weight: 1.9879988431930542 bias: 1.0335586071014404
epoch: 21  loss: 21.07901382446289  weight: 1.981933355331421 bias: 1.034103512763977
epoch: 22  loss: 21.075830459594727  weight: 1.9862544536590576 bias: 1.034956693649292
epoch: 23  loss: 21.073938369750977  weight: 1.9831126928329468 bias: 1.0355877876281738
epoch: 24  loss: 21.07270050048828  weight: 1.9853330850601196 bias: 1.0363779067993164
epoch: 25  loss: 21.071819305419922  weight: 1.9837009906768799 bias: 1.037053108215332
epoch: 26  loss: 21.07110595703125  weight: 1.9848365783691406 bias: 1.037810206413269
epoch: 27  loss: 21.070486068725586  weight: 1.9839837551116943 bias: 1.0385079383850098
epoch: 28  loss: 21.069913864135742  weight: 1.9845597743988037 bias: 1.039247751235962
epoch: 29  loss: 21.069368362426758  weight: 1.9841090440750122 bias: 1.0399566888809204
epoch: 30  loss: 21.068838119506836  weight: 1.9843961000442505 bias: 1.0406872034072876
epoch: 31  loss: 21.068307876586914  weight: 1.984152913093567 bias: 1.0414016246795654
epoch: 32  loss: 21.067781448364258  weight: 1.9842908382415771 bias: 1.042127013206482
epoch: 33  loss: 21.0672607421875  weight: 1.9841549396514893 bias: 1.0428439378738403
epoch: 34  loss: 21.066740036010742  weight: 1.9842157363891602 bias: 1.043566346168518
epoch: 35  loss: 21.066225051879883  weight: 1.9841355085372925 bias: 1.0442842245101929
epoch: 36  loss: 21.06570816040039  weight: 1.9841564893722534 bias: 1.0450047254562378
epoch: 37  loss: 21.065187454223633  weight: 1.9841045141220093 bias: 1.0457227230072021
epoch: 38  loss: 21.064668655395508  weight: 1.9841052293777466 bias: 1.046441912651062
epoch: 39  loss: 21.064157485961914  weight: 1.9840680360794067 bias: 1.0471596717834473
epoch: 40  loss: 21.063636779785156  weight: 1.984058141708374 bias: 1.0478779077529907
epoch: 41  loss: 21.063125610351562  weight: 1.984028697013855 bias: 1.0485951900482178
epoch: 42  loss: 21.062606811523438  weight: 1.9840131998062134 bias: 1.0493125915527344
epoch: 43  loss: 21.062095642089844  weight: 1.98398756980896 bias: 1.0500292778015137
epoch: 44  loss: 21.06157684326172  weight: 1.9839695692062378 bias: 1.0507458448410034
epoch: 45  loss: 21.06106948852539  weight: 1.9839458465576172 bias: 1.051461935043335
epoch: 46  loss: 21.06055450439453  weight: 1.9839262962341309 bias: 1.0521777868270874
epoch: 47  loss: 21.060043334960938  weight: 1.9839037656784058 bias: 1.0528931617736816
epoch: 48  loss: 21.059532165527344  weight: 1.9838833808898926 bias: 1.0536082983016968
epoch: 49  loss: 21.05901336669922  weight: 1.9838614463806152 bias: 1.0543230772018433
epoch: 50  loss: 21.058509826660156  weight: 1.9838409423828125 bias: 1.055037498474121
```

The loss gradually decreases during training.

### 3. Loss Graph
<img width="797" height="441" alt="image" src="https://github.com/user-attachments/assets/2e0026a8-32c8-43d7-8cd4-6da375168702" />


### 4. Prediction Graph

<img width="698" height="493" alt="image" src="https://github.com/user-attachments/assets/b764e8ff-a8c3-4186-b290-6189f33d460c" />


Paste the screenshot of the final prediction graph here.

## Result

Thus, a simple neural network regression model was developed successfully using PyTorch.

The model learned the relationship between `X` and `Y`. After 50 epochs, the learned weight was approximately `1.984` and the bias was approximately `1.055`, which are close to the original values of `2` and `1`.
