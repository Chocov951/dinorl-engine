document.getElementById("login").addEventListener("submit", async event => {
  event.preventDefault();
  const form = new FormData(event.target);
  try {
    const response = await fetch("login", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({username:form.get("username"),password:form.get("password")})});
    if (!response.ok) throw new Error("Connexion impossible. Vérifie tes identifiants ou réessaie plus tard.");
    window.location.href = ".?welcome=tutorial";
  } catch (error) { document.getElementById("login-error").textContent = error.message; }
});
