#!/usr/bin/env groovy
/*
 * CI/CD for the fraud detection platform.
 *
 * Division of labour, because this is the decision that shapes everything
 * below: Jenkins owns the *code* lifecycle - lint, test, images, infrastructure,
 * Kubernetes rollout. It does not own the *model* lifecycle. Retraining,
 * evaluation, the governance gate and promotion belong to the Kubeflow pipeline
 * in pipelines/kubeflow/fraud_pipeline.py, which already enforces
 * MIN_PR_AUC_IMPROVEMENT and `governance_report.py --strict` before it moves the
 * registry's `current` symlink. Two systems able to promote a model is two
 * systems able to promote a bad one, so Jenkins deliberately stops at compiling
 * that pipeline and proving the train -> export -> serve path still works.
 *
 * What that means in practice: the model stage here is a *smoke test*, not a
 * production training run. It trains on 40k rows with one epoch to catch the
 * class of break unit tests miss - an ONNX converter upgrade that silently
 * changes an opset requirement, a feature-contract drift between trainer and
 * server. Its governance step runs non-strict on purpose: a 40k-row sample
 * legitimately trips drift and fairness thresholds tuned for production volume,
 * so the assertion is that the checks *execute*, not that they pass.
 *
 * Agent requirements
 *   - A label `docker` on at least one agent, with a usable Docker socket and
 *     kubectl on PATH for the deploy stages.
 *   - Plugins: workflow-aggregator, docker-workflow, timestamper, junit,
 *     credentials-binding, pipeline-stage-view.
 *
 * Credentials, all referenced by ID - no secret, registry account or cluster
 * endpoint is committed to this public repository:
 *   fraudplat-registry        usernamePassword  container registry push
 *   fraudplat-kubeconfig-stg  file              staging cluster kubeconfig
 *   fraudplat-kubeconfig-prd  file              production cluster kubeconfig
 */

pipeline {
    agent none

    options {
        timestamps()
        timeout(time: 2, unit: 'HOURS')
        buildDiscarder(logRotator(numToKeepStr: '30', artifactNumToKeepStr: '10'))
        // Mirrors the GitHub Actions concurrency group this replaced: a newer
        // commit on a branch makes the older build's result irrelevant.
        disableConcurrentBuilds(abortPrevious: true)
        // Every stage checks out explicitly, or unstashes; an implicit checkout
        // on a docker agent silently re-clones into the wrong workspace.
        skipDefaultCheckout(true)
    }

    parameters {
        string(
            name: 'IMAGE_REGISTRY',
            defaultValue: 'ghcr.io/example',
            description: 'Registry prefix to push to. Set per installation; the default matches deploy/k8s/ placeholders.'
        )
        booleanParam(
            name: 'RUN_MODEL_PIPELINE',
            defaultValue: true,
            description: 'Run the train -> export -> govern -> register smoke. Turn off for a docs-only change.'
        )
        booleanParam(
            name: 'DEPLOY_PRODUCTION',
            defaultValue: false,
            description: 'Offer the production approval gate on this build. Staging deploys from main either way.'
        )
    }

    environment {
        PYTHONUNBUFFERED              = '1'
        PIP_DISABLE_PIP_VERSION_CHECK = '1'
        PIP_NO_CACHE_DIR              = '1'
        MLFLOW_DISABLE_AGENT_HINT     = '1'
        K8S_NAMESPACE                 = 'fraud'
        SERVING_IMAGE                 = 'fraudplat-serving'
        STREAMING_IMAGE               = 'fraudplat-streaming'
    }

    stages {

        stage('Checkout') {
            agent { label 'docker' }
            steps {
                script {
                    def scmVars = checkout scm
                    // Build number first so tags sort chronologically, commit
                    // second so a tag names exactly one tree. Never `latest`:
                    // a rollback has to be able to name what it is going back to.
                    env.GIT_SHA   = scmVars.GIT_COMMIT.take(12)
                    env.IMAGE_TAG = "${env.BUILD_NUMBER}-${env.GIT_SHA}"
                    echo "building ${env.IMAGE_TAG} from ${scmVars.GIT_BRANCH}"
                }
                // Stashed rather than re-cloned per stage: the parallel stages
                // below must all see the identical tree, and a re-clone of a
                // branch that moved mid-build would not.
                stash name: 'source', excludes: 'artifacts/**,.venv/**,**/__pycache__/**'
            }
        }

        stage('Verify') {
            parallel {

                stage('Lint') {
                    agent {
                        docker {
                            image 'python:3.11'
                            label 'docker'
                        }
                    }
                    steps {
                        unstash 'source'
                        sh '''
                            python -m venv .venv
                            .venv/bin/pip install --upgrade pip
                            .venv/bin/pip install ruff
                            .venv/bin/ruff check src tests scripts
                            .venv/bin/ruff format --check src tests scripts
                        '''
                    }
                }

                stage('Terraform') {
                    // Entrypoint cleared: the hashicorp image runs terraform
                    // directly, which would swallow the shell Jenkins needs.
                    agent {
                        docker {
                            image 'hashicorp/terraform:1.9'
                            label 'docker'
                            args '--entrypoint='
                        }
                    }
                    steps {
                        unstash 'source'
                        sh '''
                            terraform fmt -check -recursive infra/
                            cd infra/terraform
                            terraform init -backend=false
                            terraform validate
                        '''
                    }
                }

                stage('Kubeflow pipeline compiles') {
                    // The promote gate lives in this pipeline definition, so a
                    // break here is a break in the thing that decides whether a
                    // retrained model reaches production. Cheap to compile,
                    // expensive to discover at retraining time.
                    agent {
                        docker {
                            image 'python:3.11'
                            label 'docker'
                        }
                    }
                    steps {
                        unstash 'source'
                        sh '''
                            python -m venv .venv
                            .venv/bin/pip install --upgrade pip
                            .venv/bin/pip install -e ".[pipelines]"
                            .venv/bin/python pipelines/kubeflow/fraud_pipeline.py
                        '''
                    }
                }
            }
        }

        // Not inside the parallel block above: declarative forbids a matrix
        // nested in a parallel. The two axes still run concurrently with
        // each other - they just do not overlap the lint and validate wave.
        stage('Unit tests') {
            matrix {
                axes {
                    axis {
                        name 'PYTHON_VERSION'
                        values '3.11', '3.12'
                    }
                }
                agent {
                    docker {
                        image "python:${PYTHON_VERSION}"
                        label 'docker'
                    }
                }
                stages {
                    stage('pytest') {
                        steps {
                            unstash 'source'
                            sh '''
                                mkdir -p reports
                                python -m venv .venv
                                .venv/bin/pip install --upgrade pip
                                .venv/bin/pip install -e ".[serving,explain,dev]"
                                .venv/bin/pytest \
                                    --junitxml=reports/junit-${PYTHON_VERSION}.xml \
                                    --cov=fraudplat --cov-report=xml:reports/coverage-${PYTHON_VERSION}.xml \
                                    --cov-report=term-missing
                            '''
                        }
                    }
                }
                post {
                    always {
                        junit allowEmptyResults: false, testResults: 'reports/junit-*.xml'
                        archiveArtifacts artifacts: 'reports/coverage-*.xml', allowEmptyArchive: true
                    }
                }
            }
        }

        stage('Model pipeline') {
            when { expression { params.RUN_MODEL_PIPELINE } }
            // One agent for the whole sequence: each step consumes the artifacts
            // the last one wrote, so splitting them across agents would mean
            // stashing a trained model between every stage.
            agent {
                docker {
                    image 'python:3.11'
                    label 'docker'
                }
            }
            stages {
                stage('Install') {
                    steps {
                        unstash 'source'
                        sh '''
                            python -m venv .venv
                            .venv/bin/pip install --upgrade pip
                            .venv/bin/pip install -e ".[serving,export,explain,tracking,dev]"
                        '''
                    }
                }
                stage('Train') {
                    steps {
                        sh '.venv/bin/python scripts/train.py --rows 40000 --epochs 1 --promote'
                    }
                }
                stage('Export ONNX') {
                    // Fails on a numerical-parity regression at 1e-4, not merely
                    // on a crash - a converter that silently changes semantics
                    // produces a working export with the wrong answers.
                    steps {
                        sh '.venv/bin/python scripts/export_onnx.py'
                    }
                }
                stage('Case index') {
                    steps {
                        sh '.venv/bin/python scripts/build_case_index.py --max-cases 500'
                    }
                }
                stage('Governance') {
                    // Non-strict by design; see the header.
                    steps {
                        sh '.venv/bin/python scripts/governance_report.py'
                    }
                }
                stage('Register in MLflow') {
                    // --verify loads every registered version back out of the
                    // registry and parity-checks it against the artifact it was
                    // built from. A registry entry that scores differently from
                    // its own artifact is worse than no entry, because it will
                    // be believed.
                    steps {
                        sh '.venv/bin/python scripts/mlflow_register.py --verify'
                    }
                }
                stage('End-to-end demo') {
                    steps {
                        sh '.venv/bin/python scripts/demo.py'
                    }
                }
                stage('Latency budget') {
                    steps {
                        sh '.venv/bin/python scripts/benchmark_inference.py --iterations 200'
                    }
                }
            }
            post {
                always {
                    archiveArtifacts(
                        artifacts: 'artifacts/reports/**,artifacts/models/*/manifest.json',
                        allowEmptyArchive: true,
                        fingerprint: true
                    )
                }
            }
        }

        stage('Build images') {
            agent { label 'docker' }
            steps {
                unstash 'source'
                script {
                    // Built on every branch and PR so a broken Dockerfile fails
                    // review, pushed only from main in the next stage.
                    env.SERVING_REF   = "${params.IMAGE_REGISTRY}/${env.SERVING_IMAGE}:${env.IMAGE_TAG}"
                    env.STREAMING_REF = "${params.IMAGE_REGISTRY}/${env.STREAMING_IMAGE}:${env.IMAGE_TAG}"
                    docker.build(env.SERVING_REF, '-f docker/Dockerfile.serving .')
                    docker.build(env.STREAMING_REF, '-f docker/Dockerfile.streaming .')
                }
            }
        }

        stage('Publish images') {
            when {
                allOf {
                    branch 'main'
                    // Not redundant with the stage order: a junit step that
                    // found failing tests marks the build UNSTABLE rather than
                    // failing it, so without this an image built from a red
                    // test run would still be published.
                    expression { currentBuild.currentResult == 'SUCCESS' }
                }
            }
            agent { label 'docker' }
            steps {
                script {
                    docker.withRegistry("https://${params.IMAGE_REGISTRY.split('/')[0]}", 'fraudplat-registry') {
                        docker.image(env.SERVING_REF).push()
                        docker.image(env.STREAMING_REF).push()
                    }
                }
            }
        }

        stage('Deploy staging') {
            when { branch 'main' }
            agent { label 'docker' }
            steps {
                unstash 'source'
                deployTo('fraudplat-kubeconfig-stg', 'staging')
            }
        }

        stage('Approve production') {
            when {
                allOf {
                    branch 'main'
                    expression { params.DEPLOY_PRODUCTION }
                }
            }
            // No agent: an input step holding an executor for however long a
            // human takes to answer is how a build queue deadlocks.
            agent none
            steps {
                timeout(time: 30, unit: 'MINUTES') {
                    // `submitter` is deliberately unset rather than guessed:
                    // naming a group that does not exist in a given Jenkins
                    // blocks every approval. Set it to the release group per
                    // installation - as committed, any authenticated user can
                    // approve, which is recorded in APPROVED_BY but not limited.
                    input(
                        message: "Deploy ${env.IMAGE_TAG} to production?",
                        ok: 'Deploy',
                        submitterParameter: 'APPROVED_BY'
                    )
                }
            }
        }

        stage('Deploy production') {
            when {
                allOf {
                    branch 'main'
                    expression { params.DEPLOY_PRODUCTION }
                }
            }
            agent { label 'docker' }
            steps {
                unstash 'source'
                deployTo('fraudplat-kubeconfig-prd', 'production')
            }
            post {
                failure {
                    // A failed rollout leaves a partially-updated Deployment
                    // serving authorizations. Undo first, ask questions after.
                    withCredentials([file(credentialsId: 'fraudplat-kubeconfig-prd', variable: 'KUBECONFIG')]) {
                        sh '''
                            kubectl -n ${K8S_NAMESPACE} rollout undo deployment/fraudplat-scoring || true
                            kubectl -n ${K8S_NAMESPACE} rollout undo deployment/fraudplat-feature-writer || true
                            kubectl -n ${K8S_NAMESPACE} rollout status deployment/fraudplat-scoring --timeout=5m || true
                        '''
                    }
                }
            }
        }
    }

    post {
        success {
            echo "ok: ${env.IMAGE_TAG}"
        }
        unsuccessful {
            echo "failed: ${env.IMAGE_TAG} - see the stage view for the first red stage"
        }
        cleanup {
            node('docker') {
                // Tags accumulate on long-lived agents until the disk fills.
                sh '''
                    docker image rm -f ${SERVING_REF} ${STREAMING_REF} 2>/dev/null || true
                    docker image prune -f --filter "until=72h" || true
                '''
            }
        }
    }
}

/**
 * Roll both Deployments out to one cluster and wait for them to become ready.
 *
 * `kubectl set image` rather than applying a manifest with the tag templated in:
 * deploy/k8s/*.yaml carries a placeholder tag, and rewriting it in place would
 * make the committed manifest and the running state disagree about which is
 * authoritative. The apply reconciles everything *except* the image; the image
 * comes from this build.
 *
 * `rollout status` is what makes this a deploy rather than a submit - without
 * it the stage goes green the moment the API server accepts the object, which
 * is before any new pod has passed a readiness probe.
 */
void deployTo(String kubeconfigCredentialId, String environmentName) {
    withCredentials([file(credentialsId: kubeconfigCredentialId, variable: 'KUBECONFIG')]) {
        sh """
            set -eu
            kubectl -n \${K8S_NAMESPACE} apply -f deploy/k8s/

            kubectl -n \${K8S_NAMESPACE} set image deployment/fraudplat-scoring \
                api=${env.SERVING_REF}
            kubectl -n \${K8S_NAMESPACE} set image deployment/fraudplat-feature-writer \
                writer=${env.STREAMING_REF}

            kubectl -n \${K8S_NAMESPACE} rollout status deployment/fraudplat-scoring --timeout=10m
            kubectl -n \${K8S_NAMESPACE} rollout status deployment/fraudplat-feature-writer --timeout=10m

            echo "deployed ${env.IMAGE_TAG} to ${environmentName}"
        """
    }
}
