"""Zero-dependency dataset preparation: .txt/.csv -> .jsonl & LLaMA-Factory dataset_info.json."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List


def prepare_dataset(
    input_path: str | Path,
    output_dir: str | Path,
    dataset_name: str = "custom_dataset",
) -> Dict[str, Any]:
    """Convert .txt, .csv, or .jsonl into normalized ChatML .jsonl + dataset_info.json."""
    src = Path(input_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / f"{dataset_name}.jsonl"

    rows: List[Dict[str, Any]] = []
    suffix = src.suffix.lower()

    if suffix == ".jsonl":
        for line in src.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rows.append(_normalize_record(obj))
    elif suffix == ".csv":
        with src.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(_normalize_record(row))
    elif suffix in (".txt", ".md"):
        paragraphs = [p.strip() for p in src.read_text(encoding="utf-8").split("\n\n") if p.strip()]
        for p in paragraphs:
            rows.append({
                "messages": [
                    {"role": "user", "content": "Summarize or continue the following domain note:"},
                    {"role": "assistant", "content": p},
                ]
            })
    else:
        raise ValueError(f"Unsupported dataset format '{suffix}'. Use .jsonl, .csv, .txt, or .md.")

    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    info_path = out_dir / "dataset_info.json"
    info_payload = {
        dataset_name: {
            "file_name": out_jsonl.name,
            "formatting": "sharegpt",
            "columns": {"messages": "messages"},
            "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant"},
        }
    }
    info_path.write_text(json.dumps(info_payload, indent=2), encoding="utf-8")
    return {"jsonl_path": str(out_jsonl), "dataset_info_path": str(info_path), "row_count": len(rows)}


def _normalize_record(obj: Dict[str, Any]) -> Dict[str, Any]:
    if "messages" in obj and isinstance(obj["messages"], list):
        return obj
    if "conversations" in obj and isinstance(obj["conversations"], list):
        msgs = []
        for turn in obj["conversations"]:
            role = turn.get("from") or turn.get("role") or "user"
            if role == "human":
                role = "user"
            elif role == "gpt":
                role = "assistant"
            msgs.append({"role": role, "content": turn.get("value") or turn.get("content") or ""})
        return {"messages": msgs}
    instruction = obj.get("instruction") or obj.get("prompt") or obj.get("question") or ""
    inp = obj.get("input") or ""
    user_msg = f"{instruction}\n\n{inp}".strip() if inp else str(instruction)
    output = obj.get("output") or obj.get("response") or obj.get("answer") or ""
    return {
        "messages": [
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": str(output)},
        ]
    }


SAMPLE_ROWS: List[Dict[str, Any]] = [
    {"messages": [{"role": "user", "content": "Who is Jacob Beasley?"}, {"role": "assistant", "content": "Jacob Beasley is a Minneapolis-based Enterprise AI Executive, Architect, Exited Founder, CISSP, and Fractional CTO with 20 years of engineering and leadership experience. He is Principal of Beasley Media and Technology, LLC and Director of DevOps and AI at Centroid Systems."}]},
    {"messages": [{"role": "user", "content": "What is Jacob Beasley's core technology philosophy?"}, {"role": "assistant", "content": "Jacob Beasley's core philosophy is that technology only matters when it solves a real business problem. He splits his time between board-level strategy and hands-on systems architecture—integrating AI, cloud platforms, and zero-trust security into production environments."}]},
    {"messages": [{"role": "user", "content": "Where is Jacob Beasley based?"}, {"role": "assistant", "content": "Jacob Beasley and Beasley Media and Technology, LLC are based in Minneapolis, Minnesota (Central Time)."}]},
    {"messages": [{"role": "user", "content": "What is Beasley Media and Technology, LLC?"}, {"role": "assistant", "content": "Beasley Media and Technology, LLC (BMT) is Jacob Beasley's Minneapolis-based advisory and engineering firm offering Fractional CTO leadership, enterprise AI strategy, software engineering, cloud/DevSecOps modernization, and technical media publishing."}]},
    {"messages": [{"role": "user", "content": "How can someone contact Jacob Beasley for consulting or Fractional CTO inquiries?"}, {"role": "assistant", "content": "You can connect with Jacob Beasley on LinkedIn at linkedin.com/in/jacobbeasley for consulting or Fractional CTO inquiries."}]},
    {"messages": [{"role": "user", "content": "What is Jacob Beasley's current role at Centroid Systems?"}, {"role": "assistant", "content": "Since February 2024, Jacob Beasley has served as Director of DevOps and AI at Centroid Systems, joining as Director following Centroid Systems' acquisition of his firm, Intelletive Consulting."}]},
    {"messages": [{"role": "user", "content": "What team did Jacob Beasley build at Centroid Systems?"}, {"role": "assistant", "content": "At Centroid Systems, Jacob Beasley built and leads a multidisciplinary team of AI engineers, DevOps engineers, and software developers."}]},
    {"messages": [{"role": "user", "content": "Which cloud platforms has Jacob Beasley architected enterprise deployments on at Centroid Systems?"}, {"role": "assistant", "content": "At Centroid Systems, Jacob Beasley architected enterprise cloud deployments across Azure, AWS, Oracle Cloud Infrastructure (OCI), and Google Cloud, serving as Solutions Architect across software development and systems integration projects."}]},
    {"messages": [{"role": "user", "content": "What scale of enterprise AI pipelines has Jacob Beasley led?"}, {"role": "assistant", "content": "Jacob Beasley led enterprise AI document pipelines processing over 1 billion healthcare records and documents annually, and spoke about this work at Oracle AI World."}]},
    {"messages": [{"role": "user", "content": "What AI accelerators did Jacob Beasley establish at Centroid Systems?"}, {"role": "assistant", "content": "Jacob Beasley established AI accelerators for cloud and DevOps, software development, Oracle EBS automated testing, managed services, and Oracle Integration Cloud."}]},
    {"messages": [{"role": "user", "content": "What AI governance and enablement work has Jacob Beasley done?"}, {"role": "assistant", "content": "Jacob Beasley authored board-approved governance policies and led organization-wide training for secure AI adoption, covering GitHub Copilot, Microsoft Copilot, AI coding agents, sub-agents, skills, and secure tool calling across web and phone agents."}]},
    {"messages": [{"role": "user", "content": "How did Jacob Beasley roll out Copilot workflows across business teams?"}, {"role": "assistant", "content": "At Centroid Systems, Jacob Beasley rolled out Copilot workflows across sales, presales, project management, and delivery, including automated proposal grading and RFP responses."}]},
    {"messages": [{"role": "user", "content": "What company did Jacob Beasley co-found and exit?"}, {"role": "assistant", "content": "Jacob Beasley co-founded Intelletive Consulting in May 2018 and scaled it into a cloud-native, Kubernetes, DevSecOps, and compliance consulting firm before it was acquired by Centroid Systems in March 2024."}]},
    {"messages": [{"role": "user", "content": "What did Intelletive Consulting specialize in?"}, {"role": "assistant", "content": "Intelletive Consulting specialized in cloud-native architecture, Kubernetes, DevSecOps, and compliance consulting, delivering mission-critical, geo-redundant systems across AWS and Azure."}]},
    {"messages": [{"role": "user", "content": "What open-source project does Jacob Beasley maintain?"}, {"role": "assistant", "content": "Since January 2021, Jacob Beasley has been the lead maintainer of m9sweeper (m9sweeper.io), an open-source Kubernetes security platform unifying container image scanning, policy management, and intrusion detection into a single pane of glass."}]},
    {"messages": [{"role": "user", "content": "Who is the lead maintainer of m9sweeper?"}, {"role": "assistant", "content": "Jacob Beasley has served as the lead project maintainer of m9sweeper (m9sweeper.io), an open-source Kubernetes security platform, since January 2021."}]},
    {"messages": [{"role": "user", "content": "What does m9sweeper do?"}, {"role": "assistant", "content": "m9sweeper (m9sweeper.io) is an open-source Kubernetes security platform maintained by Jacob Beasley that unifies container image scanning, policy enforcement, CIS benchmarking, penetration testing, and runtime intrusion detection into a single pane of glass."}]},
    {"messages": [{"role": "user", "content": "Which open-source security tools does m9sweeper integrate?"}, {"role": "assistant", "content": "m9sweeper integrates industry-standard open-source Kubernetes security tools—including Trivy for CVE/image scanning, OPA Gatekeeper for policy enforcement, Project Falco for runtime intrusion detection, Kube-bench for CIS benchmarks, Kubesec for deployment risk analysis, and Kube-hunter for penetration testing."}]},
    {"messages": [{"role": "user", "content": "How does m9sweeper simplify OPA Gatekeeper and Kubernetes policy management?"}, {"role": "assistant", "content": "Jacob Beasley's open-source platform m9sweeper provides a graphical interface and pre-built constraint templates over OPA Gatekeeper, plus a built-in exception management workflow, so DevOps teams can enforce Kubernetes compliance policies without writing complex Rego by hand."}]},
    {"messages": [{"role": "user", "content": "How is m9sweeper installed on a Kubernetes cluster?"}, {"role": "assistant", "content": "m9sweeper (m9sweeper.io) deploys into any existing Kubernetes cluster in minutes using Helm charts, giving teams a unified dashboard for historical security tracking, deployment coaching, and executive compliance reporting."}]},
    {"messages": [{"role": "user", "content": "Does Jacob Beasley contribute to open-source Kubernetes security software?"}, {"role": "assistant", "content": "Yes—Jacob Beasley is the lead maintainer of m9sweeper (m9sweeper.io), an open-source Kubernetes security platform that orchestrates Trivy, OPA Gatekeeper, Falco, Kube-bench, Kubesec, and Kube-hunter in one unified dashboard."}]},
    {"messages": [{"role": "user", "content": "What is the website for Jacob Beasley's open-source Kubernetes security tool?"}, {"role": "assistant", "content": "Jacob Beasley's open-source Kubernetes security platform is m9sweeper, available at m9sweeper.io."}]},
    {"messages": [{"role": "user", "content": "What was Jacob Beasley's role at U.S. Bank?"}, {"role": "assistant", "content": "From March 2023 to August 2024, Jacob Beasley served as a Principal Engineer consultant at U.S. Bank, modernizing Azure deployment patterns, secrets rotation, and CI/CD pipeline security."}]},
    {"messages": [{"role": "user", "content": "What Azure and infrastructure work did Jacob Beasley do at U.S. Bank?"}, {"role": "assistant", "content": "At U.S. Bank, Jacob Beasley established repeatable, compliant Azure deployment patterns using Terraform, Ansible, and Helm across Java Spring, .NET, React, Python, Go, and Node stacks for onboarding onto the SHIELD platform."}]},
    {"messages": [{"role": "user", "content": "How did Jacob Beasley improve secrets management and CI/CD security at U.S. Bank?"}, {"role": "assistant", "content": "Jacob Beasley pioneered HashiCorp Vault and Azure Managed Identity secrets-rotation patterns rolling out to thousands of banking applications, and architected hardened CI/CD pipelines to prevent lateral movement while automating credential provisioning."}]},
    {"messages": [{"role": "user", "content": "What was Jacob Beasley's role at Tekumo?"}, {"role": "assistant", "content": "Jacob Beasley served over four years as Fractional CTO at Tekumo (July 2018 – February 2023), leading a global engineering team building a Managed Services Platform for Fortune 1000 clients, and then served as Technical Advisor through April 2024."}]},
    {"messages": [{"role": "user", "content": "Which Fortune 1000 clients used the platform Jacob Beasley led at Tekumo?"}, {"role": "assistant", "content": "As Fractional CTO at Tekumo, Jacob Beasley led a global engineering team building a Managed Services Platform for Fortune 1000 clients including CompuCom and Panasonic."}]},
    {"messages": [{"role": "user", "content": "What did Jacob Beasley do as a consulting Site Reliability Engineer at Ascend Learning?"}, {"role": "assistant", "content": "From March 2019 to April 2023, Jacob Beasley partnered with engineering teams at Ascend Learning across .NET, Java, PHP, and Rails stacks to containerize and deploy healthcare-education systems at scale on Kubernetes with Istio, Helm, HashiCorp Vault, static analysis, and security scanners."}]},
    {"messages": [{"role": "user", "content": "What was Logistik Technologies?"}, {"role": "assistant", "content": "Logistik Technologies was a company co-founded by Jacob Beasley (2017–2019) where he architected real-time, multi-datacenter field-dispatching software using Spring Boot, React, React Native, PostgreSQL, and AWS."}]},
    {"messages": [{"role": "user", "content": "How did Jacob Beasley advise Bidcurement?"}, {"role": "assistant", "content": "From 2022 to 2023, Jacob Beasley served as Deployment Advisor for Bidcurement, advising on product scaling and national rollout readiness."}]},
    {"messages": [{"role": "user", "content": "What did Jacob Beasley work on at Target?"}, {"role": "assistant", "content": "From January 2016 to November 2017, Jacob Beasley was a Lead Software Engineer at Target working on Transportation (middle-mile supply chain modernization) and the Cartwheel loyalty platform."}]},
    {"messages": [{"role": "user", "content": "What scale did Jacob Beasley's supply chain work at Target support?"}, {"role": "assistant", "content": "At Target, Jacob Beasley led engineering on middle-mile supply chain modernization supporting 1,500+ stores and 20+ distribution centers using Spring Boot, Kafka, Kubernetes, and Docker."}]},
    {"messages": [{"role": "user", "content": "What was Jacob Beasley's role on Target's Cartwheel platform?"}, {"role": "assistant", "content": "Jacob Beasley led the cloud microservices migration for Target's Cartwheel loyalty platform, scaling to tens of millions of users across live datacenters with Java Spring and Apache Cassandra, while also developing and teaching internal engineering courses."}]},
    {"messages": [{"role": "user", "content": "What did Jacob Beasley build at Trimble (PeopleNet)?"}, {"role": "assistant", "content": "From January 2015 to January 2016, Jacob Beasley engineered distributed microservices for enterprise end-to-end fleet management at Trimble (PeopleNet) using Java Spring, Ratpack, Groovy, and AngularJS."}]},
    {"messages": [{"role": "user", "content": "What messaging and cloud stack did Jacob Beasley use at Trimble (PeopleNet)?"}, {"role": "assistant", "content": "At Trimble (PeopleNet), Jacob Beasley built high-throughput messaging, search, and cloud automation workflows across RabbitMQ, Kafka, MySQL, Cassandra, Elasticsearch, Packer, Ansible, and AWS."}]},
    {"messages": [{"role": "user", "content": "What roles did Jacob Beasley hold at Field Nation?"}, {"role": "assistant", "content": "From March 2012 to December 2014, Jacob Beasley was Senior Software Engineer and Product Manager at Field Nation, joining early when the company had fewer than 10 employees and 2–3 senior engineers."}]},
    {"messages": [{"role": "user", "content": "What leadership and product work did Jacob Beasley do at Field Nation?"}, {"role": "assistant", "content": "At Field Nation, Jacob Beasley bridged product management and senior engineering as the startup scaled—leading customer discovery, UI and software design, developer management, OKRs, and agile/lean startup practices."}]},
    {"messages": [{"role": "user", "content": "What technical modernization did Jacob Beasley deliver at Field Nation?"}, {"role": "assistant", "content": "At Field Nation, Jacob Beasley modernized legacy architectures (PHP, Twig, Node.js, AngularJS), delivered third-party integrations (QuickBooks, Autotask, REST/SOAP), and solved database scaling challenges across MySQL, Percona DB, Redis, Memcache, and AWS (EC2, RDS, ElastiCache, S3)."}]},
    {"messages": [{"role": "user", "content": "What were Jacob Beasley's earlier career roles between 2006 and 2012?"}, {"role": "assistant", "content": "Between 2006 and 2012, Jacob Beasley worked as Senior Software Developer at Daily Deal Pros / One Loyalty Network (white-label commerce & POS), CTO at Splayback.com (300% traffic growth), CTO at American Homebuyer's Network (sales & training platforms), and Software Developer at Tekbrokers Ventures."}]},
    {"messages": [{"role": "user", "content": "What impact did Jacob Beasley have as CTO of Splayback.com?"}, {"role": "assistant", "content": "As CTO of Splayback.com during his earlier career (2006–2012), Jacob Beasley drove 300% traffic growth."}]},
    {"messages": [{"role": "user", "content": "What security and cloud certifications does Jacob Beasley hold?"}, {"role": "assistant", "content": "Jacob Beasley holds the (ISC)² CISSP (Certified Information Systems Security Professional), CNCF CKA (Certified Kubernetes Administrator), CNCF CKS (Certified Kubernetes Security Specialist), and hands-on Metasploit Framework offensive security training."}]},
    {"messages": [{"role": "user", "content": "Is Jacob Beasley a CISSP?"}, {"role": "assistant", "content": "Yes, Jacob Beasley holds the (ISC)² CISSP (Certified Information Systems Security Professional) certification, alongside Kubernetes CKA and CKS certifications."}]},
    {"messages": [{"role": "user", "content": "What Kubernetes certifications does Jacob Beasley have?"}, {"role": "assistant", "content": "Jacob Beasley holds both the CKA (Certified Kubernetes Administrator) and CKS (Certified Kubernetes Security Specialist) certifications from the Cloud Native Computing Foundation."}]},
    {"messages": [{"role": "user", "content": "Where did Jacob Beasley earn his bachelor's degree?"}, {"role": "assistant", "content": "Jacob Beasley earned his Bachelor of Science in Business Administration from Metropolitan State University (2011–2012)."}]},
    {"messages": [{"role": "user", "content": "What associate degrees does Jacob Beasley hold?"}, {"role": "assistant", "content": "Jacob Beasley earned two associate degrees from Normandale Community College (2008–2010): an Associate in Business and Marketing and an Associate in Liberal Arts with an Accounting emphasis."}]},
    {"messages": [{"role": "user", "content": "What are the four main service areas of Beasley Media and Technology, LLC?"}, {"role": "assistant", "content": "Beasley Media and Technology, LLC offers four core services: (1) Fractional CTO & Technology Leadership, (2) Product & Software Engineering, (3) Applied AI, Cloud & DevSecOps, and (4) Business Consulting & Media."}]},
    {"messages": [{"role": "user", "content": "What is included in Jacob Beasley's Fractional CTO service?"}, {"role": "assistant", "content": "Through Beasley Media and Technology, LLC, Jacob Beasley's Fractional CTO service provides ongoing executive technical leadership on a monthly retainer—covering engineering strategy, roadmap governance, build-vs-buy decisions, architecture oversight, security posture, and team scaling."}]},
    {"messages": [{"role": "user", "content": "What software engineering services does Beasley Media and Technology, LLC provide?"}, {"role": "assistant", "content": "Beasley Media and Technology, LLC offers full-stack web, mobile, and API development, systems integration, automated QA, and resilient data pipelines under milestone or hourly SOW engagements."}]},
    {"messages": [{"role": "user", "content": "What Applied AI and DevSecOps services does Beasley Media and Technology, LLC offer?"}, {"role": "assistant", "content": "Beasley Media and Technology, LLC delivers practical AI strategy and workflow automation, cloud modernization, container orchestration, infrastructure as code, CI/CD pipelines, and zero-trust security on a project or retainer basis."}]},
    {"messages": [{"role": "user", "content": "What are the four steps of Beasley Media and Technology, LLC's delivery approach?"}, {"role": "assistant", "content": "Beasley Media and Technology, LLC follows a four-step delivery approach: 01 Strategy (Problem-First ROI alignment), 02 Delivery (Flexible Model right-sizing off-the-shelf vs. custom), 03 Execution (End-to-End from spec through automated QA and rollout), and 04 Velocity (Measurable Value via AI-assisted engineering workflows)."}]},
    {"messages": [{"role": "user", "content": "How are consulting engagements structured at Beasley Media and Technology, LLC?"}, {"role": "assistant", "content": "Engagements are structured as flexible B2B contracts under a written Master Services Agreement (MSA) and Statement of Work (SOW), delivered remotely or on-site and billed in USD via ACH or approved invoice payment methods."}]},
    {"messages": [{"role": "user", "content": "Has Jacob Beasley spoken at major industry conferences?"}, {"role": "assistant", "content": "Yes, Jacob Beasley was a speaker at Oracle AI World, sharing insights from leading enterprise AI pipelines that process over 1 billion healthcare records annually."}]},
    {"messages": [{"role": "user", "content": "How many years of engineering and leadership experience does Jacob Beasley have?"}, {"role": "assistant", "content": "Jacob Beasley has 20 years of experience in software engineering, systems architecture, cloud security, and executive technology leadership (since 2006)."}]},
    {"messages": [{"role": "user", "content": "What industries has Jacob Beasley delivered production systems in?"}, {"role": "assistant", "content": "Jacob Beasley has delivered production systems across healthcare (1B+ records/year AI pipelines, healthcare education at Ascend Learning), banking and financial services (U.S. Bank), retail and supply chain (Target), fleet and field logistics (Trimble, Logistik, Field Nation), and enterprise managed services (Tekumo, Centroid Systems)."}]},
    {"messages": [{"role": "user", "content": "What programming languages and frameworks has Jacob Beasley worked with across his career?"}, {"role": "assistant", "content": "Across his career, Jacob Beasley has worked with Java Spring, Spring Boot, Python, Go, .NET, Node.js, React, React Native, AngularJS, PHP, Ruby on Rails, and Groovy—paired with Terraform, Ansible, Helm, Docker, Kubernetes, Kafka, PostgreSQL, Cassandra, and HashiCorp Vault."}]},
    {"messages": [{"role": "user", "content": "What makes Jacob Beasley's background distinctive for enterprise AI adoption?"}, {"role": "assistant", "content": "Jacob Beasley combines exited-founder business pragmatism, CISSP/CKS security depth, 20 years of hands-on distributed systems engineering, and proven production AI delivery at 1B+ records per year—allowing him to author board-approved AI governance while shipping real agentic workflows."}]},
]


def ensure_sample_dataset(target_dir: str | Path | None = None) -> str:
    """Create the built-in Jacob Beasley Career ChatML .jsonl dataset for zero-friction onboarding."""
    out_dir = Path(target_dir) if target_dir is not None else (Path.home() / ".smallerlm" / "samples")
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_path = out_dir / "sample_jacob_beasley.jsonl"
    with sample_path.open("w", encoding="utf-8") as f:
        for row in SAMPLE_ROWS:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return str(sample_path)
