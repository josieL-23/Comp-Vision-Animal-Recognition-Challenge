import torch
import torch.nn as nn

class VGG11Style(nn.Module):
    def __init__(self):
        super().__init__()
        inchannels = [3,32,64,128,128,256,256,256]
        outchannels = [32,64,128,128,256,256,256,256]  
        self.pool_layers= [1,2,4,6,8] 
        self.convs = nn.ModuleList()
        self.batchn = nn.ModuleList()                                                                                        
        for i,j in zip (inchannels,outchannels) : 
            self.convs.append(nn.Conv2d(in_channels=i,out_channels=j,kernel_size=3,stride=1,padding=1))
            self.batchn.append(nn.BatchNorm2d(j))
        
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.glavg = nn.AdaptiveAvgPool2d(1)  # averages each feature map to 1x1
        self.relu = torch.nn.ReLU()
        self.fc = nn.Linear(256,21)   # maps 256 averaged feature values to 21 class scores 
    def forward(self, x):
        for i in range(len(self.convs)):
            x = self.relu(self.batchn[i](self.convs[i](x)))
            if (i+1) in self.pool_layers:  # i is zero based
               x = self.pool(x)

        x= self.glavg(x)
        x=torch.flatten(x,1) #reshape 4D to 2D (fc needs input 2d)
        return self.fc(x)

