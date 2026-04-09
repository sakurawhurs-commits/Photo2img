import torch.nn as nn
import torch.nn.functional as F
import torch


# Define weight initialization function
def weights_init_normal(m):
    """
    Initialize model weights.
    Initialize convolution layer weights with normal distribution, and initialize bias with constant values.
    """
    classname = m.__class__.__name__  # Get the class name of the module
    if classname.find("Conv") != -1:  # If it is a convolution layer
        torch.nn.init.normal_(m.weight.data, 0.0, 0.02)  # Initialize weights with normal distribution (mean=0, std=0.02)
        if hasattr(m, "bias") and m.bias is not None:  # If bias exists
            torch.nn.init.constant_(m.bias.data, 0.0)  # Initialize bias with constant 0
    elif classname.find("BatchNorm2d") != -1:  # If it is a BatchNorm2d layer
        torch.nn.init.normal_(m.weight.data, 1.0, 0.02)  # Initialize weights with normal distribution (mean=1, std=0.02)
        torch.nn.init.constant_(m.bias.data, 0.0)  # Initialize bias with constant 0

##############################
#           RESNET
##############################


# Residual block module
class ResidualBlock(nn.Module):
    """
    Residual block module, used to build the residual network part of the generator.
    The residual block contains two convolution layers, each followed by an instance normalization layer and ReLU activation function.
    """
    def __init__(self, in_features):
        """
        Initialize residual block.
        :param in_features: Number of input features
        """
        super(ResidualBlock, self).__init__()

        # Define network structure of residual block
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),  # Use reflection padding to preserve image edge information
            nn.Conv2d(in_features, in_features, 3),  # 3x3 convolution layer
            nn.InstanceNorm2d(in_features),  # Instance normalization layer
            nn.ReLU(inplace=True),  # ReLU activation function
            nn.ReflectionPad2d(1),  # Use reflection padding again
            nn.Conv2d(in_features, in_features, 3),  # 3x3 convolution layer
            nn.InstanceNorm2d(in_features),  # Instance normalization layer
        )

    def forward(self, x):
        """
        Forward propagation.
        :param x: Input features
        :return: Output features (input features + output of residual block)
        """
        return x + self.block(x)  # Residual connection


# Generator module
class GeneratorResNet(nn.Module):
    """
    Generator network for converting images from one domain to another.
    The generator contains initial convolution blocks, downsampling layers, residual blocks, and upsampling layers.
    """
    def __init__(self, input_shape, num_residual_blocks):
        """
        Initialize generator.
        :param input_shape: Input image shape (channels, height, width)
        :param num_residual_blocks: Number of residual blocks
        """
        super(GeneratorResNet, self).__init__()

        channels = input_shape[0]  # Number of input image channels

        # Initial convolution block
        out_features = 64  # Initial number of output features
        model = [
            nn.ReflectionPad2d(channels),  # Use reflection padding
            nn.Conv2d(channels, out_features, 7),  # 7x7 convolution layer
            nn.InstanceNorm2d(out_features),  # Instance normalization layer
            nn.ReLU(inplace=True),  # ReLU activation function
        ]
        in_features = out_features  # Update number of input features

        # Downsampling
        for _ in range(2):  # Downsample twice
            out_features *= 2  # Increase number of output features
            model += [
                nn.Conv2d(in_features, out_features, 3, stride=2, padding=1),  # 3x3 convolution layer with stride 2
                nn.InstanceNorm2d(out_features),  # Instance normalization layer
                nn.ReLU(inplace=True),  # ReLU activation function
            ]
            in_features = out_features  # Update number of input features

        # Residual blocks
        for _ in range(num_residual_blocks):  # Add specified number of residual blocks
            model += [ResidualBlock(out_features)]

        # Upsampling
        for _ in range(2):  # Upsample twice
            out_features //= 2  # Decrease number of output features
            model += [
                nn.Upsample(scale_factor=2),  # Upsample by a factor of 2
                nn.Conv2d(in_features, out_features, 3, stride=1, padding=1),  # 3x3 convolution layer
                nn.InstanceNorm2d(out_features),  # Instance normalization layer
                nn.ReLU(inplace=True),  # ReLU activation function
            ]
            in_features = out_features  # Update number of input features

        # Output layer
        model += [
            nn.ReflectionPad2d(channels),  # Use reflection padding
            nn.Conv2d(out_features, channels, 7),  # 7x7 convolution layer
            nn.Tanh(),  # Use Tanh activation to normalize output to [-1, 1]
        ]

        self.model = nn.Sequential(*model)  # Combine all layers into a sequential model

    def forward(self, x):
        """
        Forward propagation.
        :param x: Input image
        :return: Converted image
        """
        return self.model(x)


##############################
#        Discriminator
##############################


# Discriminator module
class Discriminator(nn.Module):
    """
    Discriminator network for judging whether an image is real.
    The discriminator uses PatchGAN structure and outputs patch-level discrimination results.
    """
    def __init__(self, input_shape):
        """
        Initialize discriminator.
        :param input_shape: Input image shape (channels, height, width)
        """
        super(Discriminator, self).__init__()

        channels, height, width = input_shape  # Input image channels, height and width

        # Calculate output shape (PatchGAN)
        self.output_shape = (1, height // 2 ** 4, width // 2 ** 4)  # Output shape: (1, height/16, width/16)

        # Define discriminator block
        def discriminator_block(in_filters, out_filters, normalize=True):
            """
            Define one block of the discriminator.
            :param in_filters: Number of input features
            :param out_filters: Number of output features
            :param normalize: Whether to use instance normalization
            :return: One discriminator block
            """
            layers = [nn.Conv2d(in_filters, out_filters, 4, stride=2, padding=1)]  # 4x4 convolution layer with stride 2
            if normalize:
                layers.append(nn.InstanceNorm2d(out_filters))  # Instance normalization layer
            layers.append(nn.LeakyReLU(0.2, inplace=True))  # LeakyReLU activation function
            return layers

        # Build discriminator model
        self.model = nn.Sequential(
            *discriminator_block(channels, 64, normalize=False),  # First block without normalization
            *discriminator_block(64, 128),
            *discriminator_block(128, 256),
            *discriminator_block(256, 512),
            nn.ZeroPad2d((1, 0, 1, 0)),  # Use zero padding
            nn.Conv2d(512, 1, 4, padding=1)  # Final 4x4 convolution layer to output discrimination result
        )

    def forward(self, img):
        """
        Forward propagation.
        :param img: Input image
        :return: Discrimination result
        """
        return self.model(img)