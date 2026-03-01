const API_URL = "http://127.0.0.1:5000";

// ==========================================
// 1. GLOBAL LOGIC (Runs on ALL pages)
// ==========================================

// On every page load, update the cart count in the Navbar
document.addEventListener('DOMContentLoaded', () => {
    updateCartCount();
});

// Helper: Get cart from local storage
function getCart() {
    return JSON.parse(localStorage.getItem('cart') || "[]");
}

// Helper: Save cart and update UI
function saveCart(cart) {
    localStorage.setItem('cart', JSON.stringify(cart));
    updateCartCount();
}

// Helper: Update the number in the Navbar
function updateCartCount() {
    const countSpan = document.getElementById('cart-count');
    if (countSpan) {
        const cart = getCart();
        countSpan.textContent = cart.length;
    }
}

// ==========================================
// 2. LOGIN PAGE LOGIC
// ==========================================
if (window.location.pathname.includes('login.html')) {
    const loginForm = document.querySelector('form');
    if (loginForm) {
        loginForm.onsubmit = function(e) {
            e.preventDefault();
            // MVP: Just redirect to home
            // Set login state
            localStorage.setItem("isLoggedIn", "true");
            localStorage.setItem("username", document.getElementById('username').value);
            window.location.href = "home.html";
        };
    }
}

// ==========================================
// 3. HOME PAGE LOGIC
// ==========================================
if (window.location.pathname.includes('home.html')) {
    // Define the function used by the "Add to Cart" buttons
    window.addToCart = function(name, price) {
        const cart = getCart();
        cart.push({ name: name, price: parseFloat(price) });
        saveCart(cart);
        alert(`Added ${name} to cart!`);
    };
}

// ==========================================
// 4. SEARCH PAGE LOGIC (UPDATED AGENT UI)
// ==========================================
if (window.location.pathname.includes('search.html')) {

    // A. Preview Image Function
    window.previewImage = function() {
        const file = document.getElementById('imageInput').files[0];
        if(file) {
            const preview = document.getElementById('imagePreview');
            preview.src = URL.createObjectURL(file);
            preview.classList.remove('hidden');
        }
    };

    // B. Main Agent Function (Renamed to match HTML)
    window.runAgent = async function() {
        const fileInput = document.getElementById('imageInput');
        const file = fileInput ? fileInput.files[0] : null;

        // 1. Validation: Image is mandatory
        if (!file) {
            alert("Please upload an image first.");
            return;
        }

        // 2. Setup UI
        const logDiv = document.getElementById('agentLog');
        logDiv.innerHTML = "Agent started... Loading Image to GPU...<br>";
        
        // 3. Prepare Data
        const formData = new FormData();
        formData.append('image', file);
        // Note: No text description needed for pure visual search

        try {
            // 4. Send to Backend
            const res = await fetch(`${API_URL}/api/search_agent`, { 
                method: 'POST', 
                body: formData 
            });
            const data = await res.json();

            // 5. Handle Errors
            if (data.error) {
                logDiv.innerHTML += `<br><span style='color:red'>ERROR: ${data.error}</span>`;
                return;
            }

            // 6. Animate the Logs (Simulating AI "Thinking")
            if (data.agent_path) {
                for (const step of data.agent_path) {
                    // Add cool color coding for effect
                    let colorStyle = "color:#0f0"; // Green default
                    if(step.includes("YOLO")) colorStyle = "color:yellow";
                    if(step.includes("FashionCLIP")) colorStyle = "color:cyan";
                    
                    logDiv.innerHTML += `<span style="${colorStyle}">> ${step}</span><br>`;
                    logDiv.scrollTop = logDiv.scrollHeight; // Auto-scroll
                    
                    // Delay for dramatic effect (0.6s)
                    await new Promise(r => setTimeout(r, 600)); 
                }
            }

            // 7. Handle Success Match
            if (data.result) {
                logDiv.innerHTML += "<br><b>SUCCESS: Match Found.</b>";
                
                // Show Result Box
                document.getElementById('resultSection').classList.remove('hidden');
                document.getElementById('resultImg').src = `${API_URL}/images/${data.result.id}.jpg`;
                document.getElementById('resultId').innerText = data.result.id;
                
                // Auto-fill the "Buy ID" box for convenience
                const buyInput = document.getElementById('productIdInput');
                if(buyInput) buyInput.value = data.result.id;
                
            } else {
                logDiv.innerHTML += "<br><b>FAILURE: Agent could not find a match.</b>";
            }

        } catch (err) {
            console.error(err);
            logDiv.innerHTML += "<br><span style='color:red'>SYSTEM ERROR: Server unreachable.</span>";
        }
    };

    // C. "Find Item by ID" Function
    window.searchProduct = function() {
        const pid = document.getElementById('productIdInput').value;
        if (!pid) return alert("Please enter an ID!");

        document.getElementById('productResultCard').style.display = 'none';

        fetch(`${API_URL}/api/product/${pid}`)
            .then(response => response.json())
            .then(data => {
                if (data.status === "error") {
                    alert("Product not found! Check the ID.");
                } else {
                    document.getElementById('productResultCard').style.display = 'inline-block';
                    document.getElementById('buyImage').src = `${API_URL}/images/${data.id}.jpg`;
                    document.getElementById('buyName').innerText = data.name;
                    document.getElementById('buyCategory').innerText = "Category: " + data.category;
                    document.getElementById('buyPrice').innerText = data.price;
                }
            })
            .catch(error => console.error('Error:', error));
    };

    // D. Add Searched Item to Cart
    window.addSearchedToCart = function() {
        const name = document.getElementById('buyName').innerText;
        const priceText = document.getElementById('buyPrice').innerText;
        
        // Clean price string (remove currency symbol) to get float
        const price = parseFloat(priceText.replace(/[^0-9.]/g, ''));
        
        const cart = getCart();
        cart.push({ name: name, price: price });
        saveCart(cart);
        
        alert(name + " has been added to your cart!");
    };
}

// ==========================================
// 5. CHECKOUT PAGE LOGIC
// ==========================================
if (window.location.pathname.includes('checkout.html')) {
    
    const cart = getCart();
    const container = document.getElementById('cart-items');
    const totalEl = document.getElementById('total-price');

    if (cart.length === 0) {
        container.innerHTML = "<p>Your cart is empty.</p>";
        totalEl.textContent = "0.00";
    } else {
        container.innerHTML = "";
        let total = 0;
        
        cart.forEach((item) => {
            total += parseFloat(item.price);
            
            // Create item row
            const div = document.createElement('div');
            div.style.borderBottom = "1px solid #eee";
            div.style.padding = "10px";
            div.style.display = "flex";
            div.style.justifyContent = "space-between";
            div.innerHTML = `
                <span>${item.name}</span>
                <span>$${item.price.toFixed(2)}</span>
            `;
            container.appendChild(div);
        });
        totalEl.textContent = total.toFixed(2);
    }
    
    // Optional: Add Pay logic if not inline
    window.payNow = function() {
        alert('Payment Successful! Project Demo Complete.');
        localStorage.removeItem('cart'); // Clear cart
        window.location.href = "home.html";
    }
}

// Global Logout
function logout() {
    localStorage.removeItem("isLoggedIn");
    localStorage.removeItem("username");
    window.location.href = "login.html";
}