# soulgenesis_final_stable.py
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
import numpy as np
import matplotlib.pyplot as plt
import time
from PIL import Image
import io
import base64

# Set page config
st.set_page_config(
    page_title="SoulGenesis - Final Stable",
    page_icon="✅",
    layout="wide"
)

# Simple CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #6c5ce7;
        text-align: center;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# Ultra-stable model
class StableEncoder(nn.Module):
    def __init__(self, soul_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, soul_dim)
        )
    
    def forward(self, x):
        return self.net(x)

class StableDecoder(nn.Module):
    def __init__(self, soul_dim=256):
        super().__init__()
        self.fc = nn.Linear(soul_dim, 128 * 4 * 4)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        x = self.fc(x)
        x = x.view(-1, 128, 4, 4)
        return self.net(x)

class StableSoulGenesis(nn.Module):
    def __init__(self, soul_dim=256):
        super().__init__()
        self.encoder = StableEncoder(soul_dim)
        self.decoder = StableDecoder(soul_dim)
    
    def forward(self, x):
        soul_seed = self.encoder(x)
        reconstructed = self.decoder(soul_seed)
        return reconstructed, soul_seed

# Image processing
def pil_to_tensor(pil_img):
    """Convert PIL image to tensor (32x32 fixed size)"""
    pil_img = pil_img.resize((32, 32))
    img_array = np.array(pil_img).astype(np.float32)
    
    if len(img_array.shape) == 2:  # Grayscale
        img_array = np.stack([img_array] * 3, axis=0)
    else:  # RGB
        img_array = img_array.transpose(2, 0, 1)  # HWC to CHW
    
    img_array = img_array / 255.0
    return torch.tensor(img_array).unsqueeze(0)

def tensor_to_pil(tensor):
    """Convert tensor to PIL image"""
    tensor = tensor.squeeze(0).detach().cpu()
    if tensor.dim() == 3 and tensor.size(0) == 3:
        tensor = tensor.permute(1, 2, 0)  # CHW to HWC
    
    img_array = (tensor.numpy() * 255).astype(np.uint8)
    return Image.fromarray(img_array)

def get_image_download_link(img, filename="reconstructed.png"):
    """Generate download link for image"""
    buffered = io.BytesIO()
    img.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return f'<a href="data:image/png;base64,{img_str}" download="{filename}">📥 Download Reconstructed Image</a>'

# Training function for single image
def train_single_image(model, image_tensor, epochs, device):
    """Train model on a single image"""
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        
        reconstructed, _ = model(image_tensor)
        loss = F.l1_loss(reconstructed, image_tensor)
        
        loss.backward()
        optimizer.step()
        
        losses.append(loss.item())
        
        progress = (epoch + 1) / epochs
        progress_bar.progress(progress)
        status_text.text(f"Epoch {epoch+1}/{epochs} - Loss: {loss.item():.4f}")
        
        time.sleep(0.1)
    
    return losses

# Simple dataset without DataLoader issues
def create_sample_images(num_samples=4):
    """Create sample images without Dataset class"""
    samples = []
    for i in range(num_samples):
        img = np.zeros((3, 32, 32), dtype=np.float32)
        
        if i == 0:  # Gradient
            for row in range(32):
                img[0, row, :] = row / 32
        elif i == 1:  # Square
            img[1, 8:24, 8:24] = 1.0
        elif i == 2:  # Circle
            for row in range(32):
                for col in range(32):
                    if (row-16)**2 + (col-16)**2 < 64:
                        img[2, row, col] = 1.0
        else:  # Checkerboard
            for row in range(32):
                for col in range(32):
                    if (row//8 + col//8) % 2 == 0:
                        img[0, row, col] = 1.0
                        img[1, row, col] = 1.0
        
        samples.append(torch.tensor(img))
    
    return torch.stack(samples)  # Now all same shape

def main():
    st.markdown('<h1 class="main-header">✅ SoulGenesis - Final Stable</h1>', unsafe_allow_html=True)
    
    # Simple configuration
    st.sidebar.header("⚙️ Settings")
    soul_dim = st.sidebar.slider("Soul Seed Size", 128, 512, 256)
    epochs = st.sidebar.slider("Training Epochs", 10, 50, 20)
    
    device = "cpu"
    
    # Main content - Upload section
    st.markdown("### 📤 Upload Your Image")
    
    uploaded_file = st.file_uploader("Choose an image file", type=["png", "jpg", "jpeg"])
    
    if uploaded_file is not None:
        try:
            # Load and display uploaded image
            pil_image = Image.open(uploaded_file).convert("RGB")
            st.image(pil_image, caption="Original Uploaded Image", use_column_width=True)
            
            # Convert to tensor
            input_tensor = pil_to_tensor(pil_image).to(device)
            
            # Initialize model
            model = StableSoulGenesis(soul_dim=soul_dim).to(device)
            
            # Train on this single image
            st.info("🔄 Training model on your image...")
            
            with st.spinner("Training in progress..."):
                losses = train_single_image(model, input_tensor, epochs, device)
            
            # Reconstruct
            model.eval()
            with torch.no_grad():
                recon_tensor, soul_seed = model(input_tensor)
                recon_pil = tensor_to_pil(recon_tensor)
            
            # Display results
            col1, col2 = st.columns(2)
            with col1:
                st.image(pil_image.resize((32, 32)), caption="Original (32x32)", use_column_width=True)
            with col2:
                st.image(recon_pil, caption="Reconstructed (32x32)", use_column_width=True)
            
            # Calculate metrics
            final_loss = losses[-1]
            st.success(f"✅ Training complete! Final loss: {final_loss:.4f}")
            
            # Download link
            st.markdown(get_image_download_link(recon_pil), unsafe_allow_html=True)
            
            # Soul seed info
            with st.expander("🔮 Soul Seed Information"):
                st.write(f"Soul seed shape: {soul_seed.shape}")
                st.write(f"Compression ratio: {32*32*3/soul_dim:.1f}:1")
                st.write(f"Original size: {32*32*3} values")
                st.write(f"Compressed size: {soul_dim} values")
                
                if final_loss < 0.1:
                    st.success("🎉 Excellent quality reconstruction!")
                elif final_loss < 0.2:
                    st.info("👍 Good quality reconstruction")
                else:
                    st.warning("⚠️ Fair quality - try more training epochs")
        
        except Exception as e:
            st.error(f"❌ Error processing image: {str(e)}")
            st.info("Please try a different image or reduce the soul seed size")
    
    # Sample training section - SIMPLIFIED
    st.markdown("---")
    st.markdown("### 🎯 Quick Sample Demo")
    
    if st.button("🚀 Run Quick Demo", type="secondary"):
        # Create sample images directly (no Dataset class)
        sample_images = create_sample_images(4).to(device)
        model = StableSoulGenesis(soul_dim=soul_dim).to(device)
        
        # Quick training on samples
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        losses = []
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for epoch in range(min(epochs, 15)):  # Max 15 epochs for demo
            model.train()
            optimizer.zero_grad()
            
            reconstructed, _ = model(sample_images)
            loss = F.l1_loss(reconstructed, sample_images)
            
            loss.backward()
            optimizer.step()
            
            losses.append(loss.item())
            
            progress = (epoch + 1) / min(epochs, 15)
            progress_bar.progress(progress)
            status_text.text(f"Epoch {epoch+1}/{min(epochs, 15)} - Loss: {loss.item():.4f}")
            
            time.sleep(0.1)
        
        st.success(f"✅ Demo complete! Final loss: {losses[-1]:.4f}")
        
        # Show results
        model.eval()
        with torch.no_grad():
            recons, _ = model(sample_images)
            
            st.write("**Demo Results (Original vs Reconstructed):**")
            for i in range(4):
                col1, col2 = st.columns(2)
                with col1:
                    orig_img = tensor_to_pil(sample_images[i].unsqueeze(0))
                    st.image(orig_img, caption=f"Original {i+1}", use_column_width=True)
                with col2:
                    recon_img = tensor_to_pil(recons[i].unsqueeze(0))
                    st.image(recon_img, caption=f"Reconstructed {i+1}", use_column_width=True)

    # Information section
    st.markdown("---")
    st.markdown("### 📊 How It Works")
    
    st.info("""
    **SoulGenesis Compression:**
    1. **Upload** any image → resized to 32×32
    2. **Encode** into a tiny "soul seed" (256 numbers)
    3. **Compress** 3,072 values → 256 values (12:1 ratio)
    4. **Decode** back to image with good quality
    
    **Loss Values:**
    - < 0.1: Excellent reconstruction
    - 0.1-0.2: Good quality  
    - 0.2-0.3: Fair quality
    - > 0.3: Needs more training
    
    **Pro Tip:** Use 20+ epochs and 256 soul dimension for best results!
    """)

if __name__ == "__main__":
    main()